"""Separate local challenge-score check. Exclude both evaluation sets before fitting and tuning."""

import csv
import hashlib
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import stats
from sklearn import decomposition as dec

from caps import (
    GroupCache,
    arguments,
    choice,
    estimates,
    load,
    modify,
    split,
    steps_for,
    target,
    threadpool_limits,
    write,
)
from vendor import core_metrics as kit

HERE = Path(__file__).resolve().parent
W = dict(des=0.25, dcs=0.25, mmd=0.30, css=0.20)


def idhash(v):
    return hashlib.sha256(np.asarray(v, dtype="<i8").tobytes()).hexdigest()[:16]


def dense(A):
    return np.ascontiguousarray(A.toarray(), dtype=np.float32)


def chunk_de(y, r, block=512):
    # The Mann-Whitney calculation is per gene. BH still sees ALL 32,285 p-values together.
    test = stats.mannwhitneyu

    def tiled(a, b, axis, alternative):
        assert axis == 0 and alternative == "two-sided" and a.shape[1] == b.shape[1]
        values = [
            test(a[:, i : i + block], b[:, i : i + block], axis=0, alternative="two-sided")
            for i in range(0, a.shape[1], block)
        ]
        return tuple(np.concatenate(c) for c in zip(*values))

    with patch.object(stats, "mannwhitneyu", tiled):
        return kit.de_genes(y, r)


def score(p, y, r, de, pc):
    def precomputed(a, b, alpha, min_lfc):
        assert a is y and b is r and alpha == 0.05 and min_lfc == 0.25
        return de

    class FixedPCA:
        def __init__(self, n_components, random_state):
            assert n_components == pc.n_components == 30 and random_state == pc.random_state == 0

        def fit(self, a):
            assert a is y
            return pc

    with patch.object(kit, "de_genes", precomputed):
        status = kit.de_score(p, y, r)
    with patch.object(dec, "PCA", FixedPCA):
        dist = kit.mmd_unbiased(p, y, seed=0)
    raw = dict(
        des=status["score"],
        dcs=kit.de_direction(p, y, r),
        mmd=dist,
        css=kit.variogram_score(p, y, seed=0),
    )
    assert all(np.isfinite(x) for x in raw.values())
    return raw


def run(args):
    assert (
        hashlib.sha256(Path(kit.__file__).read_bytes()).hexdigest()
        == "3be7099a0c9a7ad5b609f86078871ed8290ed0bd8916b0cb3e14fb9831909f31"
    )
    with (HERE / "anchors.csv").open(encoding="utf-8-sig") as file:
        ref = {(int(r["draw"]), r["arm"]): r for r in csv.DictReader(file)}
    start = time.time()
    d = load(args)
    rx = np.random.default_rng(2026122051).permutation(len(d.gs))
    yy = np.random.default_rng(2026122052).permutation(len(d.gt))
    hist = []
    for j in range(9):
        draw = j + 1
        source = rx[j * 1706 : (j + 1) * 1706]
        T, H = np.split(yy[j * 2498 : (j + 1) * 2498], 2)
        keep = np.ones(len(d.gt), dtype=bool)
        keep[np.r_[T, H]] = False
        fit, val = split(d.gt, 2026122350 + j, 2, keep)
        assert len(np.unique(np.r_[fit, val, T, H])) == len(d.gt) == sum(map(len, [fit, val, T, H]))
        raw = estimates(d, fit)
        cache = GroupCache(d, source)
        (scores,) = cache.evaluate(raw, [target(d, val)])
        best, ties = choice(scores, "weighted")
        del cache
        base = d.x[source]
        src = d.gs[source]
        r = dense(base)
        t = dense(d.y[T])
        de = chunk_de(t, r)
        pc = dec.PCA(n_components=30, random_state=0).fit(t)
        scored = {}
        for arm, lim in [
            ("copy", "0.00"),
            ("upper", "upper"),
            ("legacy", "legacy"),
            ("cap25", "0.25"),
            ("cap40", "0.40"),
            ("cap50", "0.50"),
            ("free", "free"),
            ("tuned", best),
        ]:
            if arm in ("copy", "upper"):
                values = score(r if arm == "copy" else dense(d.y[H]), t, r, de, pc)
                old = ref[draw, arm]
                assert (idhash(source), idhash(T), idhash(H)) == (
                    old["ref_hash"],
                    old["T"],
                    old["H"],
                )
                for k in W:
                    assert abs(float(old[k]) - values[k]) < 1e-6, (arm, draw, k, old[k], values[k])
                if arm == "copy":
                    floor = values
                    scored[tuple(np.zeros(12))] = values
                else:
                    ceiling = values
                vals = {k: (50.0 if arm == "copy" else 100.0) for k in W}
            else:
                st = steps_for(raw, lim)
                if tuple(st) not in scored:
                    pred, _ = modify(base, src, d.b, d.a, st, d.pm, d.pc, d.cc)
                    scored[tuple(st)] = score(dense(pred), t, r, de, pc)
                values = scored[tuple(st)]
                vals = {
                    k: 100
                    * kit.skill(
                        values[k], floor[k], ceiling[k], lower_is_better=k in ("mmd", "css")
                    )
                    for k in W
                }
            hist.append(
                dict(
                    draw=draw,
                    arm=arm,
                    limit=lim,
                    selected=best,
                    validation_ties=ties,
                    n_fit=len(fit),
                    n_select=len(val),
                    n_target=len(T),
                    n_upper=len(H),
                    n_sources=len(source),
                    **vals,
                    total=sum(w * vals[k] for k, w in W.items()),
                    **{k + "_raw": v for k, v in values.items()},
                )
            )
        for k in W:
            for x, goal in [(floor, 50.0), (ceiling, 100.0)]:
                assert (
                    abs(
                        100
                        * kit.skill(x[k], floor[k], ceiling[k], lower_is_better=k in ("mmd", "css"))
                        - goal
                    )
                    < 1e-9
                )
        write(args.out / "four.csv", hist)
        print(
            draw,
            best,
            round(time.time() - start, 1),
            [(r["arm"], round(r["total"], 4)) for r in hist[-8:]],
            flush=True,
        )
    print("OK", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(arguments())
