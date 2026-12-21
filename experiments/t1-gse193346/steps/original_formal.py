"""Reproduce the frozen E12.5 CopyLast/damped-group pair, without historical imports.

Adapted from Statistic 641b109. Rebuilds public gene ordering from the first stage and checks its signature.
Uses only authorized E8.5/E9.5/E10.5 data and the public T1:test gene panel.
It does not evaluate hidden E12.5 truth or contact the challenge API.
"""
import argparse
import h5py
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

SEED, N_GROUPS, N_CELLS = 20261122, 12, 2000
HERE = Path(__file__).resolve().parent


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def normalize_log(x):
    counts = np.expm1(dense(x).astype(np.float64))
    totals = counts.sum(1, keepdims=True)
    assert np.all(totals > 0)
    return np.log1p(counts * (10000 / totals)).astype(np.float32)


def read_stage(path, genes):
    data = ad.read_h5ad(path)
    assert data.var_names.tolist() == genes, f'Gene order mismatch: {path.name}'
    return data.X.tocsr() if sparse.issparse(data.X) else np.asarray(data.X)


def assign(x, pca, clusters):
    return np.concatenate([
        clusters.predict(pca.transform(normalize_log(x[i:i + 256])))
        for i in range(0, x.shape[0], 256)
    ])


def group_means(x, groups):
    counts = np.bincount(groups, minlength=N_GROUPS)
    assert np.all(counts > 0)
    return np.stack([
        np.asarray(x[groups == k].sum(axis=0, dtype=np.float64)).ravel() / count
        for k, count in enumerate(counts)
    ])


def split_means(x, groups):
    rng = np.random.default_rng(SEED)
    result = [[], []]
    for k in range(N_GROUPS):
        pieces = np.array_split(rng.permutation(np.flatnonzero(groups == k)), 2)
        for bucket, rows in zip(result, pieces):
            bucket.append(np.asarray(x[rows].sum(axis=0, dtype=np.float64)).ravel() / len(rows))
    return np.stack(result)


def step_sizes(early, middle_halves, latest):
    history = middle_halves - early
    changes = latest - middle_halves[::-1]
    cross = np.einsum('ikg,ikg->k', history, changes) / 2
    energy = np.einsum('kg,kg->k', history[0], history[1])
    return np.clip(np.divide(cross, energy, out=np.zeros_like(cross), where=energy > 0), 0, 0.5)


def source_rows(groups):
    rng = np.random.default_rng(SEED)
    counts = np.bincount(groups)
    exact = N_CELLS * counts / counts.sum()
    quotas = np.floor(exact).astype(int)
    quotas[np.argsort(-(exact - quotas), kind='stable')[:N_CELLS - quotas.sum()]] += 1
    return rng.permutation(np.concatenate([
        rng.choice(np.flatnonzero(groups == k), n, replace=False)
        for k, n in enumerate(quotas)
    ]))


def correct_cells(base, groups, recent, previous, steps):
    direction = steps[:, None] * (recent - previous)
    gain = 1 + np.divide(direction, recent, out=np.zeros_like(recent), where=recent > 0)
    gain = np.clip(gain, 0.8, 1.2)
    changed = base.copy()
    for k, step in enumerate(steps):
        if step == 0:
            continue
        mask = groups == k
        values = np.expm1(base[mask].astype(np.float64) * gain[k])
        changed[mask] = np.log1p(values * (10000 / values.sum(axis=1, keepdims=True)))
    assert np.array_equal(base > 0, changed > 0)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True,
                        help='Directory containing raw/T1 and p3/T1 (the project data directory).')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='A new directory; existing directories are rejected to preserve frozen artifacts.')
    parser.add_argument('--reference-dir', type=Path,
                        help='Optional directory containing both original submitted h5ad files.')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists():
        parser.error('output-dir already exists; choose a new directory.')
    # Read recorded order from an authorized file, then compare it with the public test gene panel signature.
    expected={Path(k).name:v for v,k in [line.split() for line in (HERE/'raw_data.sha256').read_text().splitlines()]}
    with h5py.File(args.data_root / 'raw/T1/E8.5_RNA.h5ad','r') as raw:
        genes=raw['var']['_index'].asstr()[:].tolist()
    assert hashlib.sha256(('\n'.join(genes)+'\n').encode('utf8')).hexdigest()=='2aeae4cd284933956242bbc9c5ab4f565c1d2acc7cc3fd3037977e4bce8be4bf'
    assert len(genes) == len(set(genes)) == 32285
    paths = [args.data_root / name for name in [
        'raw/T1/E8.5_RNA.h5ad', 'raw/T1/E9.5_RNA.h5ad', 'p3/T1/E10.5_RNA.h5ad']]
    for path in paths:
        if not path.is_file():
            parser.error(f'Missing authorized input: {path}')
        assert sha256(path)==expected[path.name]
    out.mkdir(parents=True)
    print('Reading three authorized stages...', flush=True)
    stages = [read_stage(path, genes) for path in paths]
    rng = np.random.default_rng(SEED)
    sampled = np.vstack([
        normalize_log(x[rng.choice(x.shape[0], 1500, replace=False)]) for x in stages[:2]
    ])
    print('Fitting early PCA20 and KMeans12...', flush=True)
    pca = PCA(20, svd_solver='randomized', random_state=SEED).fit(sampled)
    clusters = KMeans(N_GROUPS, n_init=10, random_state=SEED).fit(pca.transform(sampled))
    groups = [assign(x, pca, clusters) for x in stages]
    a, b, c = [group_means(x, g) for x, g in zip(stages, groups)]
    steps = step_sizes(a, split_means(stages[1], groups[1]), c)
    rows = source_rows(groups[2])
    baseline = dense(stages[2][rows])
    proposal = correct_cells(baseline, groups[2][rows], c, b, steps)
    np.save(out / 'source_rows_E10.5.npy', rows)
    np.savez_compressed(out / 'parameters.npz', steps=steps, source_groups=groups[2][rows],
                        early_means=a, middle_means=b, latest_means=c,
                        pca_mean=pca.mean_, pca_components=pca.components_,
                        cluster_centers=clusters.cluster_centers_)
    report = {'seed': SEED, 'target': 'E12.5', 'hidden_truth_used': False,
              'scope': 'Artifact reproduction, not a new accuracy experiment.',
              'data_files': {p.name: sha256(p) for p in paths},
              'shape': list(proposal.shape), 'fitted_steps': steps.tolist(),
              'unique_source_cells': int(len(np.unique(rows))),
              'source_indices_sha256': sha256(out / 'source_rows_E10.5.npy'),
              'versions': {p: version(p) for p in ['numpy', 'scipy', 'anndata', 'pandas',
                                                 'scikit-learn', 'threadpoolctl']},
              'outputs': {}}
    for name, values in [('copylast', baseline), ('damped_group', proposal)]:
        print('Writing and checking ' + name + '...', flush=True)
        assert np.isfinite(values).all() and values.min() >= 0
        for block in np.array_split(values, 20):
            np.testing.assert_allclose(np.expm1(block.astype(np.float64)).sum(axis=1), 10000, rtol=1e-5)
        path = out / (name + '_E12.5.h5ad')
        ad.AnnData(values, obs=pd.DataFrame(index=[f'prediction_{i}' for i in range(N_CELLS)]),
                   var=pd.DataFrame(index=genes)).write_h5ad(path, compression='gzip', compression_opts=1)
        check = ad.read_h5ad(path)
        assert check.var_names.tolist() == genes and np.array_equal(check.X, values)
        row = {'filename': path.name, 'sha256': sha256(path), 'bytes': path.stat().st_size}
        if args.reference_dir:
            ref_path = args.reference_dir / path.name
            reference = ad.read_h5ad(ref_path)
            assert reference.var_names.tolist() == genes and reference.shape == values.shape
            error = max(float(np.max(np.abs(values[i:i + 128].astype(np.float64) -
                                             dense(reference.X[i:i + 128]))))
                        for i in range(0, len(values), 128))
            row['reference_sha256'] = sha256(ref_path)
            row['matrix_max_absolute_difference'] = error
            row['matrix_exact_match'] = error == 0
            assert error == 0, 'Reproduction differs: inspect versions and numerical backend.'
        report['outputs'][name] = row
    (out / 'reproduction.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
