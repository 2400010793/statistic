"""Tune a symmetric bound with strictly separate fit, selection and evaluation cells."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from clip_check import (
    PANEL,
    REF,
    SEED,
    G,
    K,
    draw,
    eval_rows,
    f,
    inputs,
    modify,
    raw_alpha,
    sums,
    threadpool_limits,
    write,
)

GRID = [i / 20 for i in range(13)] + [0.75, 1.0, np.inf]
METRICS = ("weighted", "fixed", "pooled")
BASE = [SEED, 2026122201, 2026122202, 2026122203]


def load(args):
    args.out.mkdir(parents=True, exist_ok=True)
    pm, pc, cc, g8, g9, g10 = inputs(args.data, args.cache)
    x8 = f.read_stage(args.data / "raw/T1/E8.5_RNA.h5ad", PANEL)
    a = f.group_means(x8, g8)
    del x8
    x = f.read_stage(args.data / "raw/T1/E9.5_RNA.h5ad", PANEL)
    b = f.group_means(x, g9)
    bh = f.split_means(x, g9)
    y = f.read_stage(args.data / "p3/T1/E10.5_RNA.h5ad", PANEL)
    assert [len(g8), len(g9), len(g10)] == [16787, 17057, 24979]
    return SimpleNamespace(a=a, b=b, bh=bh, x=x, y=y, gs=g9, gt=g10, pm=pm, pc=pc, cc=cc)


def split(g, seed, nparts, mask=None):
    rng = np.random.default_rng(seed)
    chosen = np.flatnonzero(mask) if mask is not None else np.arange(len(g))
    p = [np.array_split(rng.permutation(chosen[g[chosen] == k]), nparts) for k in G]
    parts = [np.concatenate([v[j] for v in p]) for j in range(nparts)]
    assert np.array_equal(np.sort(np.concatenate(parts)), chosen)
    return parts


def target(d, idx):
    n = np.bincount(d.gt[idx], minlength=K)
    assert (n > 0).all()
    return sums(d.y[idx], d.gt[idx]) / n[:, None], n / n.sum()


def estimates(d, idx):
    return raw_alpha(d.a, d.bh, target(d, idx)[0])


def key(h):
    return "free" if h == np.inf else f"{h:.2f}"


def choice(records, metric):
    loss = np.array([records[key(h)][metric] for h in GRID])
    ties = np.flatnonzero(loss <= loss.min() + 1e-14)
    return key(GRID[ties[0]]), ",".join(key(GRID[i]) for i in ties)


def steps_for(raw, name):
    if name == "legacy":
        return np.clip(raw, 0, 0.5)
    if name == "free":
        return raw
    h = float(name)
    return np.clip(raw, -h, h)


class GroupCache:
    """A source cell is changed by its own cluster's alpha only. Cache disjoint contributions."""

    def __init__(self, d, source):
        self.d = d
        self.base = d.x[source]
        self.g = d.gs[source]
        self.freq = np.bincount(self.g, minlength=K)
        assert np.all(self.freq > 0)
        self.blocks = [self.base[self.g == k] for k in G]
        self.pool = {}
        self.static = {0.0, *[float(z) for h in GRID if np.isfinite(h) for z in (h, -h)]}

    def part(self, k, step):
        if (k, step) in self.pool:
            return self.pool[k, step]
        q = self.blocks[k]
        src = np.full(q.shape[0], k, dtype=int)
        if not step:
            pred, lab = q, src
        else:
            d = self.d
            st = np.zeros(K)
            st[k] = step
            pred, lab = modify(q, src, d.b, d.a, st, d.pm, d.pc, d.cc)
        labs, code, n = np.unique(lab, return_inverse=True, return_counts=True)
        v = sparse.csr_matrix(
            (np.ones(len(lab)), (code, np.arange(len(lab)))), shape=(len(labs), len(lab))
        )
        block = (v @ pred).toarray()
        self.pool[k, step] = (labs, n, block, block.sum(0))
        return self.pool[k, step]

    def combine(self, steps):
        m = np.zeros((K, len(PANEL)))
        count = np.zeros(K, dtype=int)
        fixed = np.zeros_like(m)
        for k, t in enumerate(steps):
            labs, n, block, total = self.part(k, t)
            count[labs] += n
            m[labs] += block
            fixed[k] = total
        assert np.all(count > 0) and count.sum() == len(self.g)
        return m / count[:, None], count, fixed / self.freq[:, None]

    def check(self, steps, m, n, fixed):
        pred, labels = modify(
            self.base, self.g, self.d.b, self.d.a, steps, self.d.pm, self.d.pc, self.d.cc
        )
        np.testing.assert_array_equal(n, np.bincount(labels))
        np.testing.assert_allclose(m, sums(pred, labels) / n[:, None], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            fixed, sums(pred, self.g) / self.freq[:, None], rtol=0, atol=1e-12
        )
        truth = f.correct_cells(self.base.toarray(), self.g, self.d.b, self.d.a, steps)
        np.testing.assert_allclose(pred.toarray(), truth, rtol=0, atol=1e-6)

    def evaluate(self, raw, targets, check=False):
        self.pool = {k: v for k, v in self.pool.items() if k[1] in self.static}
        seen = {}
        allout = [{} for _ in targets]
        for name in [*[key(h) for h in GRID], "legacy"]:
            st = steps_for(raw, name)
            token = tuple(st)
            if token not in seen:
                m, n, fixed = self.combine(st)
                if check and name in ("0.25", "0.50"):
                    self.check(st, m, n, fixed)
                losses = []
                for truth, w in targets:
                    wg, pooled, _ = eval_rows(m, n, truth, w)
                    fx = np.sqrt(w @ np.mean((fixed - truth) ** 2, axis=1))
                    losses.append(dict(weighted=wg, pooled=pooled, fixed=fx))
                seen[token] = losses
            for out, res in zip(allout, seen[token]):
                out[name] = res
        return allout


def full(d, out):
    c = f.group_means(d.y, d.gt)
    alpha = raw_alpha(d.a, d.bh, c)
    np.testing.assert_allclose(np.clip(alpha, 0, 0.5), REF["fitted_steps"], rtol=0, atol=1e-12)
    idx = f.source_rows(d.gt)
    g = d.gt[idx]
    rows = []
    for name in [*[key(h) for h in GRID], "legacy"]:
        st = steps_for(alpha, name)
        change = np.flatnonzero(st != alpha)
        rows.append(
            dict(
                limit=name,
                groups_changed=len(change),
                source_rows_changed=int(np.isin(g, change).sum()),
                group_ids=",".join(map(str, change)),
                **{f"alpha_{k}": st[k] for k in G},
            )
        )
    write(out / "full.csv", rows)
    # Directly verify equality of symmetric 0.50 and free forecasts on all 2,000 rows.
    original = d.y[idx].toarray()
    unrestricted = f.correct_cells(original, g, c, d.b, alpha)
    at50 = f.correct_cells(original, g, c, d.b, steps_for(alpha, "0.50"))
    np.testing.assert_array_equal(at50, unrestricted)
    print(
        "Full-data max |alpha|",
        max(abs(alpha)),
        "verified identical matrices",
        at50.shape,
        flush=True,
    )


def run(args):
    start = time.time()
    d = load(args)
    full(d, args.out)
    caches = [GroupCache(d, draw(d.gs, np.random.default_rng(s))) for s in BASE]
    logs = []
    curves = []
    coefs = []
    for i in range(20):
        a, b, c = split(d.gt, 2026122250 + i, 3)
        raw = estimates(d, a)
        val = target(d, b)
        test = target(d, c)
        coefs.append(
            dict(
                trial=i + 1,
                n_fit=len(a),
                n_val=len(b),
                n_test=len(c),
                **{f"alpha_{k}": raw[k] for k in G},
            )
        )
        for j, cache in enumerate(caches):
            vr, tr = cache.evaluate(raw, [val, test], check=(i == j == 0))
            shared = dict(source_seed=BASE[j], trial=i + 1, max_abs_alpha=max(abs(raw)))
            for name in vr:
                curves.append(
                    dict(
                        **shared,
                        limit=name,
                        **{f"val_{k}": v for k, v in vr[name].items()},
                        **{f"test_{k}": v for k, v in tr[name].items()},
                    )
                )
            for criterion in METRICS:
                pick, ties = choice(vr, criterion)
                logs.append(
                    dict(
                        **shared,
                        criterion=criterion,
                        limit=pick,
                        ties=ties,
                        val_chosen=vr[pick][criterion],
                        test_chosen=tr[pick][criterion],
                        test_50=tr["0.50"][criterion],
                        test_free=tr["free"][criterion],
                        gain_v_50=tr["0.50"][criterion] - tr[pick][criterion],
                        **{"chosen_" + k: v for k, v in tr[pick].items()},
                    )
                )
        if i == 0 or (i + 1) % 5 == 0:
            for path, data in [("curves.csv", curves), ("choices.csv", logs), ("fit.csv", coefs)]:
                write(args.out / path, data)
            print("trials", i + 1, "elapsed", round(time.time() - start, 1), flush=True)
    print("OK", flush=True)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    return p.parse_args()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(arguments())
