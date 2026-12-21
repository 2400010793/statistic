"""Recreate aggregate T1 checks and two examples shown in the final talk. Offline only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
FORMAL = ROOT / "experiments/t1-e125-20261126"
sys.path.insert(0, str(FORMAL))
import reproduce_damped_group as model

STAGES = ("E8.5", "E9.5", "E10.5")
EXAMPLES = {12: 38, 24: 7}  # slide row numbers start at 1, cluster IDs start at 0
GENES = ("Celf2", "Actb", "Tbx5", "Sox2")


def compute(root):
    names = (ROOT / "panels/T1__test.genes.txt").read_text().splitlines()
    key = {Path(p).name: h for h, p in (line.split() for line in
           (FORMAL / "raw_data.sha256").read_text().splitlines())}
    xs, counts = [], {}
    for stage in STAGES:
        path = root / ("p3" if stage == "E10.5" else "raw") / "T1" / f"{stage}_RNA.h5ad"
        if model.sha256(path) != key[path.name]:
            raise ValueError(f"{stage} input differs from the team's recorded file")
        x = model.read_stage(path, names)
        if hasattr(x, "eliminate_zeros"):
            x.eliminate_zeros()  # explicit stored zeros are not detected genes
            detected = int(x.count_nonzero())
        else:
            detected = int(np.count_nonzero(x))
        counts[stage] = {"cells": int(x.shape[0]), "detected": detected,
                         "average_detected": round(detected / x.shape[0], 6),
                         "zero_percent": round(100 * (1 - detected / np.prod(x.shape)), 6)}
        xs.append(x)
    rng = np.random.default_rng(model.SEED)
    fit = np.vstack([model.normalize_log(x[rng.choice(x.shape[0], 1500, replace=False)])
                     for x in xs[:2]])
    pca = PCA(20, svd_solver="randomized", random_state=model.SEED).fit(fit)
    train = pca.transform(fit)
    del fit
    results = {"stages": counts, "seed": model.SEED, "n_genes": len(names),
               "pca_variance": round(float(pca.explained_variance_ratio_.sum()), 7)}
    for k, row in EXAMPLES.items():
        model.N_GROUPS = k
        clusters = KMeans(k, n_init=10, random_state=model.SEED).fit(train)
        ids = [model.assign(x, pca, clusters) for x in xs]
        a, b, c = [model.group_means(x, labels) for x, labels in zip(xs, ids)]
        halves = model.split_means(xs[1], ids[1])
        steps = model.step_sizes(a, halves, c)
        selected = model.source_rows(ids[2])
        origin = int(selected[row - 1])
        target_group = int(ids[2][origin])
        source = model.dense(xs[2][selected])
        prediction = model.correct_cells(source, ids[2][selected], c, b, steps)
        if len(np.unique(selected)) != 2000 or not np.array_equal(source > 0, prediction > 0):
            raise ValueError("Source uniqueness or zero pattern check failed")
        g = target_group
        # Audit the two inner products independently of step_sizes.
        u = halves[:, g, :] - a[g]
        v = c[g] - halves[:, g, :]
        cross = (u[0] @ v[1] + u[1] @ v[0]) / 2
        energy = u[0] @ u[1]
        gains = np.zeros_like(c[g])
        np.divide(steps[g] * (c[g] - b[g]), c[g], out=gains, where=c[g] > 0)
        before = source[row - 1].astype(float)
        scaled = before * np.clip(1 + gains, 0.8, 1.2)
        factor = 10000 / np.expm1(scaled).sum()
        np.testing.assert_allclose(np.log1p(factor * np.expm1(scaled)), prediction[row - 1], atol=1e-6)
        vals = {}
        for gene in GENES:
            j = names.index(gene)
            vals[gene] = [round(float(t), 6) for t in (a[g, j], b[g, j], c[g, j],
                          before[j], scaled[j], prediction[row - 1, j])]
        results[str(k)] = {
            "slide_row": row, "source_row": origin + 1, "group": g,
            "group_history": [int((y == g).sum()) for y in ids],
            "quotas": np.bincount(ids[2][selected], minlength=k).tolist(),
            "alpha": round(float(steps[g]), 7), "cross": round(float(cross), 6),
            "energy": round(float(energy), 6), "changed": int(np.any(prediction != source, axis=1).sum()),
            "row_nonzero": int(np.count_nonzero(before)), "normalization": round(float(factor), 8),
            "gene_columns": ["mean_E8.5", "mean_E9.5", "mean_E10.5", "source", "scaled", "renormalized"],
            "genes": vals,
        }
        del source, prediction
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        got = compute(args.data_root)
    print(json.dumps(got, indent=2, ensure_ascii=False))
    expected_path = Path(__file__).with_name("examples.json")
    if expected_path.exists():
        expected = json.loads(expected_path.read_text())
        for key in ("stages", "seed", "n_genes"):
            if got[key] != expected[key]:
                raise ValueError(f"Stage information mismatch for {key}")
        for k in ("12", "24"):
            for key in ("slide_row", "source_row", "group", "group_history", "quotas", "changed", "row_nonzero"):
                if got[k][key] != expected[k][key]:
                    raise ValueError(f"Different clustering or sampling at K={k}: {key}")
            for key in ("alpha", "cross", "energy", "normalization"):
                np.testing.assert_allclose(got[k][key], expected[k][key], atol=2e-6)
            for gene in GENES:
                np.testing.assert_allclose(got[k]["genes"][gene], expected[k]["genes"][gene], atol=2e-6)
        print("Verified the two archived examples.", file=sys.stderr)


if __name__ == "__main__":
    main()
