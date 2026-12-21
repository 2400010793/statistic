"""Descriptive single gene, selected by the most negative dot-product contribution in cluster 4."""

import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from clip_check import PANEL, f, inputs, raw_alpha, write


def main(data, out, cache):
    _, _, _, *gs = inputs(data, cache)
    mu = []
    for i, (file, g) in enumerate(
        zip(("raw/T1/E8.5_RNA.h5ad", "raw/T1/E9.5_RNA.h5ad", "p3/T1/E10.5_RNA.h5ad"), gs)
    ):
        x = f.read_stage(data / file, PANEL)
        mu.append(f.group_means(x, g))
        if i == 1:
            bh = f.split_means(x, g)
        if i < 2:
            del x
    a, b, c = mu
    alpha = raw_alpha(a, bh, c)
    k = 4
    ix = f.source_rows(gs[2])
    ix = ix[gs[2][ix] == k]
    orig = x[ix].toarray()
    gl = gs[2][ix]
    example = int(np.argmin((b[k] - a[k]) * (c[k] - b[k])))
    unclipped = f.correct_cells(orig, gl, c, b, np.minimum(alpha, 0.5))
    frozen = f.correct_cells(orig, gl, c, b, np.clip(alpha, 0, 0.5))
    assert np.array_equal(frozen, orig)
    row = dict(
        group=k,
        gene=PANEL[example],
        E85=a[k, example],
        E95=b[k, example],
        E105=c[k, example],
        alpha=alpha[k],
        n_source=len(gl),
        E125_clip_source_mean=frozen[:, example].mean(dtype=float),
        E125_allow_source_mean=unclipped[:, example].mean(dtype=float),
    )
    print(row)
    write(out / "example.csv", [row])


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
