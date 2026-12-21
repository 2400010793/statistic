"""Test the lower bound on alpha in stratified same-stage half replays. No network or hidden data."""

import argparse
import csv
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances_argmin
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "t1-e125-20261126"))
import reproduce_damped_group as f  # noqa: E402

SEED = f.SEED
K = f.N_GROUPS
G = np.arange(K)
PANEL = (REPO / "panels/T1__test.genes.txt").read_text().splitlines()
REF = json.loads(
    (REPO / "analysis/results/p3_preparation/damped_group_forecast/results.json").read_text()
)


def inputs(root, cache=None):
    paths = [
        root / file
        for file in ("raw/T1/E8.5_RNA.h5ad", "raw/T1/E9.5_RNA.h5ad", "p3/T1/E10.5_RNA.h5ad")
    ]
    if cache is not None and cache.exists():
        z = np.load(cache)
        return [z[k] for k in ("pm", "pc", "cc", "g8", "g9", "g10")]
    rng = np.random.default_rng(SEED)
    stages = [f.read_stage(p, PANEL) for p in paths]
    sample = np.vstack(
        [f.normalize_log(x[rng.choice(x.shape[0], 1500, replace=False)]) for x in stages[:2]]
    )
    print("Fitting the original E8.5 / E9.5 clusters", flush=True)
    pca = PCA(20, svd_solver="randomized", random_state=SEED).fit(sample)
    km = KMeans(K, n_init=10, random_state=SEED).fit(pca.transform(sample))
    groups = [f.assign(x, pca, km) for x in stages]
    params = [pca.mean_, pca.components_, km.cluster_centers_, *groups]
    if cache is not None:
        np.savez(cache, **dict(zip(("pm", "pc", "cc", "g8", "g9", "g10"), params)))
    return params


def draw(labels, rng):
    counts = np.bincount(labels)
    exact = f.N_CELLS * counts / counts.sum()
    quota = np.floor(exact).astype(int)
    quota[np.argsort(-(exact - quota), kind="stable")[: f.N_CELLS - quota.sum()]] += 1
    return rng.permutation(
        np.concatenate(
            [rng.choice(np.flatnonzero(labels == k), n, replace=False) for k, n in enumerate(quota)]
        )
    )


def raw_alpha(a, halves, y):
    h = halves - a
    num = np.einsum("ikg,ikg->k", h, y - halves[::-1]) / 2
    den = np.einsum("kg,kg->k", h[0], h[1])
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def setup(args):
    pm, pc, cc, g8, g9, g10 = inputs(args.data, args.cache)
    means = []
    types = []
    for i, (file, g) in enumerate(
        zip(("raw/T1/E8.5_RNA.h5ad", "raw/T1/E9.5_RNA.h5ad", "p3/T1/E10.5_RNA.h5ad"), (g8, g9, g10))
    ):
        data = ad.read_h5ad(args.data / file)
        assert data.var_names.tolist() == PANEL
        x = data.X.tocsr()
        means.append(f.group_means(x, g))
        sub = data.obs["celltype"].astype(str).to_numpy()[g == 4]
        name, n = np.unique(sub, return_counts=True)
        types.append(
            dict(
                stage=["E8.5", "E9.5", "E10.5"][i],
                n=len(sub),
                most_frequent=name[np.argmax(n)],
                count=int(n.max()),
                fraction=n.max() / len(sub),
            )
        )
        if i == 1:
            bh = f.split_means(x, g)
            rng = np.random.default_rng(SEED)
            rows = draw(g9, rng)
            np.testing.assert_array_equal(rows, f.source_rows(g9))
            src = x[rows]
        del data
    a, b, c = means
    full = raw_alpha(a, bh, c)
    np.testing.assert_allclose(np.clip(full, 0, 0.5), REF["fitted_steps"], rtol=0, atol=1e-12)
    print("Verified original 12 steps. Group 4 annotations", types, flush=True)
    write(args.out / "group4_annotations.csv", types)
    write(
        args.out / "full_alpha.csv",
        [
            dict(
                group=k,
                raw=full[k],
                used=np.clip(full[k], 0, 0.5),
                source_count=int((g9[rows] == k).sum()),
                eval_pool_count=int((g10 == k).sum()),
            )
            for k in G
        ],
    )
    return pm, pc, cc, a, b, c, bh, src, g9[rows], x, g10, rng


def mapped(x, pm, pc, cc):
    return pairwise_distances_argmin(x @ pc.T - (pm @ pc.T), cc)


def modify(source, groups, b, a, steps, pm, pc, cc):
    # The original transform, evaluated on stored nonzeros. Each row stays on its support.
    diff = steps[:, None] * (b - a)
    gain = np.clip(1 + np.divide(diff, b, out=np.zeros_like(b), where=b > 0), 0.8, 1.2)
    updated = source.copy()
    ptr = source.indptr
    active = steps[groups] != 0
    assert np.all(np.diff(ptr) > 0)
    mult = np.repeat(groups, np.diff(ptr))
    vals = np.expm1(source.data * gain[mult, source.indices])
    scale = 10000 / np.add.reduceat(vals, ptr[:-1])
    temp = np.log1p(vals * np.repeat(scale, np.diff(ptr)))
    temp[~np.repeat(active, np.diff(ptr))] = source.data[~np.repeat(active, np.diff(ptr))]
    updated.data = temp.astype(source.dtype)
    assert np.isfinite(updated.data).all() and (updated.data >= 0).all()
    # The reclassification in the archived experiment uses normalize_log before PCA.
    xx = updated.copy()
    counts = np.expm1(xx.data.astype("float64"))
    scale = 10000 / np.add.reduceat(counts, ptr[:-1])
    xx.data = np.log1p(counts * np.repeat(scale, np.diff(ptr))).astype("float32")
    labels = mapped(xx, pm, pc, cc)
    return updated, labels


def sums(x, lab):
    v = sparse.csr_matrix((np.ones(len(lab)), (lab, np.arange(len(lab)))), shape=(K, len(lab)))
    return (v @ x).toarray()


def eval_rows(m, n, truth, w):
    err = np.mean((m - truth) ** 2, axis=1)
    return np.sqrt(w @ err), np.sqrt(np.mean(((n / n.sum()) @ m - w @ truth) ** 2)), np.sqrt(err)


def main(args):
    args.out.mkdir(exist_ok=True, parents=True)
    pm, pc, cc, a, b, c, bh, src, gs, y, gt, rng = setup(args)
    idx = [np.flatnonzero(gt == k) for k in G]
    counts = np.bincount(gt)
    n1 = (counts + 1) // 2
    base_counts = np.bincount(gs)
    base_mean = sums(src, gs) / base_counts[:, None]
    sg = src.toarray()
    logs = []
    by_group = []
    for rep in range(args.repetitions):
        # Initialize once to match the archived split. Other draws continue the same RNG.
        first = np.concatenate([rng.permutation(ix)[:n] for ix, n in zip(idx, n1)])
        left = sums(y[first], gt[first])
        folds = [
            (left / n1[:, None], n1),
            ((c * counts[:, None] - left) / (counts - n1)[:, None], counts - n1),
        ]
        for fold, (cal, ncal) in enumerate(folds):
            truth, n = folds[1 - fold]
            w = n / n.sum()
            raw = raw_alpha(a, bh, cal)
            clip = np.clip(raw, 0, 0.5)
            signed = np.minimum(raw, 0.5)
            only = np.where(G == 4, signed, clip)
            modes = {"copy": np.zeros(K), "clip": clip, "allow_negative": signed, "only_4": only}
            if rep == 0:
                reference = REF["replay"][fold]
                assert (
                    ncal.sum() == reference["n_calibration"]
                    and n.sum() == reference["n_evaluation"]
                )
                np.testing.assert_allclose(clip, reference["steps"], rtol=0, atol=1e-12)
            metrics = {}
            for name, steps in modes.items():
                if name == "copy":
                    pred = src
                    gl = gs
                    means = keep = base_mean
                    freq = base_counts
                else:
                    if name != "only_4":
                        pred, gl = modify(src, gs, b, a, steps, pm, pc, cc)
                        if name == "clip":
                            orig = pred
                            original_labels = gl
                        else:
                            rev = pred
                            reversed_labels = gl
                    else:
                        pred = orig.copy()
                        mask = gs == 4
                        change = np.repeat(mask, np.diff(pred.indptr))
                        pred.data[change] = rev.data[change]
                        gl = np.where(mask, reversed_labels, original_labels)
                    freq = np.bincount(gl, minlength=K)
                    means = sums(pred, gl) / freq[:, None]
                    keep = sums(pred, gs) / base_counts[:, None]
                    if rep == 0 and name != "only_4":
                        target = f.correct_cells(sg, gs, b, a, steps)
                        np.testing.assert_allclose(pred.toarray(), target, rtol=0, atol=1e-6)
                        check = np.concatenate(
                            [
                                mapped(f.normalize_log(t), pm, pc, cc)
                                for t in np.array_split(target, 10)
                            ]
                        )
                        np.testing.assert_array_equal(check, gl)
                        del target
                wg, pooled, per = eval_rows(means, freq, truth, w)
                fixed, _, fixedper = eval_rows(keep, base_counts, truth, w)
                if rep == 0 and name in ("copy", "clip"):
                    row = reference[{"copy": "copy", "clip": "candidate"}[name]]
                    np.testing.assert_allclose(
                        [wg, pooled],
                        [row["within_group_rmse"], row["pooled_rmse"]],
                        rtol=0,
                        atol=1e-9,
                    )
                metrics[name] = (wg, pooled, per, fixed, fixedper)
                logs.append(
                    dict(
                        split=rep + 1,
                        fold=fold + 1,
                        method=name,
                        n_cal=ncal.sum(),
                        n_test=n.sum(),
                        alpha4=steps[4],
                        within_group_rmse=wg,
                        pooled_rmse=pooled,
                        group4_rmse=per[4],
                        fixed_within_rmse=fixed,
                        fixed_group4_rmse=fixedper[4],
                        n_switched=(gl != gs).sum(),
                    )
                )
            for k in G:
                by_group.append(
                    dict(
                        split=rep + 1,
                        fold=fold + 1,
                        group=k,
                        n_cal=ncal[k],
                        n_test=n[k],
                        raw=raw[k],
                        clipped=clip[k],
                        allowed=signed[k],
                        clip_rmse=metrics["clip"][2][k],
                        allow_rmse=metrics["allow_negative"][2][k],
                        clip_fixed_rmse=metrics["clip"][4][k],
                        allow_fixed_rmse=metrics["allow_negative"][4][k],
                    )
                )
            if rep == 0:
                print("original half", fold + 1, "raw", raw, "\n", logs[-4:], flush=True)
        if rep == 0 or (rep + 1) % 5 == 0 or rep + 1 == args.repetitions:
            write(args.out / "replays.csv", logs)
            write(args.out / "by_group.csv", by_group)
            print("Completed paired splits", rep + 1, flush=True)
    print("OK. Original two folds replicated, only the alpha lower bound varied.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--cache", type=Path)
    with threadpool_limits(limits=2):
        main(parser.parse_args())
