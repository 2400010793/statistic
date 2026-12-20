"""Fit a prespecified ridge-shrunk type-mean trend; generate P2 predictions.

Loss for each shared type: ||delta-v||_2^2 + alpha*||v||_2^2.
One-day training interval; alpha=1 gives v=delta/2. No target data used.
Composition stays at E9.5; unmatched types have zero velocity.
"""
from pathlib import Path
import hashlib
import json
import importlib.metadata
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analysis/results/initial_model'
OUT.mkdir(parents=True, exist_ok=True)
SEED, N, ALPHA = 20261115, 2000, 1.0
panel = (ROOT / 'panels/T1__val.genes.txt').read_text().splitlines()
means, counts = {}, {}
for stage in ['E8.5', 'E9.5']:
    a = ad.read_h5ad(ROOT / f'data/raw/T1/{stage}_RNA.h5ad')
    assert a.var_names.tolist() == panel
    x = sp.csr_matrix(a.X, dtype=np.float32)
    ct = a.obs['celltype'].astype(str).to_numpy()
    names, codes, ns = np.unique(ct, return_inverse=True, return_counts=True)
    indicator = sp.csr_matrix((np.ones(len(ct)), (codes, np.arange(len(ct)))), shape=(len(names), len(ct)))
    mu = (indicator @ x).toarray() / ns[:, None]
    means[stage] = dict(zip(names, mu))
    counts[stage] = dict(zip(names.tolist(), ns.tolist()))
    if stage == 'E9.5':
        late_x, late_ct = x, ct
    del a, x, indicator

rng = np.random.default_rng(SEED)
# Largest-remainder allocation fixes composition to within one generated cell.
names = sorted(counts['E9.5'])
expected = np.array([counts['E9.5'][k] for k in names]) / len(late_ct) * N
allocation = np.floor(expected).astype(int)
allocation[np.argsort(-(expected-allocation), kind='stable')[:N-allocation.sum()]] += 1
indices = np.concatenate([rng.choice(np.flatnonzero(late_ct == k), size=n, replace=True) for k,n in zip(names, allocation)])
rng.shuffle(indices)
base = late_x[indices].toarray()
sample_types = late_ct[indices]
pred = base.copy()
fits, negative = {}, 0
for k in names:
    shared = k in means['E8.5']
    delta = means['E9.5'][k] - means['E8.5'][k] if shared else np.zeros(len(panel))
    velocity = delta / (1 + ALPHA)
    rows = np.flatnonzero(sample_types == k)
    raw = base[rows] + velocity.astype(np.float32)
    negative += int((raw < 0).sum())
    pred[rows] = np.maximum(raw, 0)
    fits[k] = {'shared': shared, 'generated_cells': len(rows),
               'mean_squared_delta': float(np.mean(delta**2)),
               'ridge_objective_per_gene': float(np.mean((delta-velocity)**2 + ALPHA*velocity**2))}
assert np.isfinite(pred).all() and (pred >= 0).all()
assert np.any(pred != base)
meta = {'train_stages': ['E8.5','E9.5'], 'prediction_stage': 'E10.5', 'split': 'val',
        'seed': SEED, 'n_cells': N, 'n_genes': len(panel), 'alpha': ALPHA, 'lambda': 1/(1+ALPHA),
        'selection': 'Prespecified initial setting; no E10.5 labels or scores used',
        'composition': 'E9.5 proportions with largest-remainder rounding',
        'pca': False, 'negative_clipping_fraction': negative / pred.size,
        'prediction_vs_copy_mean_absolute_change': float(np.mean(np.abs(pred-base))),
        'types': fits, 'files': {},
        'versions': {k: importlib.metadata.version(k) for k in ['anndata','numpy','scipy','h5py','pandas']}}
np.savez_compressed(OUT / 'fit_parameters.npz', genes=np.array(panel), types=np.array(names),
    velocities=np.array([(means['E9.5'][k]-means['E8.5'][k])/(1+ALPHA) if k in means['E8.5'] else np.zeros(len(panel)) for k in names]),
    sampled_source_indices=indices)
for name, values in [('copy_last',base),('ridge_type_shift',pred)]:
    result = ad.AnnData(X=values, obs=pd.DataFrame(index=[f'pred_{i:04d}' for i in range(N)]), var=pd.DataFrame(index=panel))
    dest = OUT / f'{name}_E10.5.h5ad'
    result.write_h5ad(dest, compression='gzip', compression_opts=1)
    check = ad.read_h5ad(dest)
    assert check.shape == (N,len(panel)) and check.var_names.tolist() == panel
    assert len(check.obs.columns)==0 and np.array_equal(check.X,values)
    assert np.isfinite(check.X).all() and np.min(check.X)>=0
    meta['files'][name] = {'path': str(dest), 'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(), 'bytes': dest.stat().st_size}
    print(name, dest.stat().st_size, flush=True)
(OUT / 'run_manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
print('clipping fraction:',meta['negative_clipping_fraction'],flush=True)
