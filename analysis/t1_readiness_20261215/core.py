"""Small deterministic utilities for the two-stage retrospective experiment."""
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np

HERE = Path(__file__).resolve().parent
K, SEED, P = 12, 20261122, 32285
ARMS = dict(copy=0., forward=.25, reverse=-.25, larger=.50)
SEEDS = [SEED, 20261210, 20261211] + list(range(2026121501, 2026121510))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def read_stage(path, panel):
    obj = ad.read_h5ad(path)
    genes = panel.read_text().splitlines()
    assert obj.var_names.tolist() == genes and len(set(genes)) == len(genes) == P
    x = obj.X.tocsr()
    x.sort_indices()
    x.eliminate_zeros()
    assert x.dtype == np.float32 and np.isfinite(x.data).all() and x.data.min() > 0
    ann = obj.obs.celltype.astype(str).to_numpy()
    assert np.diff(x.indptr).min() > 0
    totals = np.add.reduceat(np.expm1(x.data), x.indptr[:-1], dtype=np.float64)
    np.testing.assert_allclose(totals, 10000, rtol=1e-5)
    label, count = np.unique(ann, return_counts=True)
    info = dict(shape=list(x.shape), obs_columns=list(obj.obs.columns),
                density=x.nnz / (x.shape[0]*P), median_detected=float(np.median(np.diff(x.indptr))),
                cp10k_min_max=[totals.min(), totals.max()],
                labels=dict(zip(label.tolist(), count.tolist())))
    return x, ann, info


def norm(x):
    v = np.expm1(x.toarray().astype(np.float64))
    return np.log1p(v * (1e4/v.sum(1, keepdims=True))).astype('f4')


def assign(x, pca, km):
    return np.concatenate([km.predict(pca.transform(norm(x[i:i+256])))
                           for i in range(0, x.shape[0], 256)])


def count_groups(g):
    counts = np.bincount(g, minlength=K)
    assert counts.size == K and counts.min() > 0
    return counts


def annotations(ann, g):
    result = []
    for k in range(K):
        labels, n = np.unique(ann[g == k], return_counts=True)
        result.append(dict(sorted(zip(labels.tolist(), n.tolist()), key=lambda t: -t[1])))
    return result


def group_means(x, g):
    n = count_groups(g)
    return np.array([np.asarray(x[g == k].sum(axis=0, dtype=np.float64)).ravel()/n[k]
                     for k in range(K)])


def quotas(counts, m):
    exact = m * counts/counts.sum()
    q = np.floor(exact).astype(int)
    q[np.argsort(-(exact-q), kind='stable')[:m-q.sum()]] += 1
    assert (q > 0).all() and (q <= counts).all() and q.sum() == m
    return q


def draw(g, seed):
    q = quotas(count_groups(g), 2000)
    rng = np.random.default_rng(seed)
    rows = rng.permutation(np.concatenate([
        rng.choice(np.flatnonzero(g == k), m, replace=False) for k,m in enumerate(q)]))
    assert np.unique(rows).size == 2000
    return rows


def transform(x, g, a, b, step):
    # Evaluate the pointwise decoder on CSR nonzeros, preserving support exactly.
    if step == 0:
        return x, np.zeros(x.shape[0])
    gain = np.clip(1+np.divide(step*(b-a), b, out=np.zeros_like(b), where=b>0), .8, 1.2)
    y = x.copy()
    edit = np.empty(x.shape[0])
    for i in range(0, x.shape[0], 512):
        j = min(i+512, x.shape[0])
        start, end = x.indptr[i], x.indptr[j]
        old = x.data[start:end].astype('f8')
        indptr = x.indptr[i:j+1]-start
        ids = np.repeat(g[i:j], np.diff(indptr))
        z = np.expm1(old * gain[ids, x.indices[start:end]])
        sums = np.add.reduceat(z, indptr[:-1])
        values = np.log1p(z*np.repeat(1e4/sums, np.diff(indptr))).astype('f4')
        y.data[start:end] = values
        edit[i:j] = np.add.reduceat((values-old)**2, indptr[:-1])/P
        np.testing.assert_allclose(np.add.reduceat(np.expm1(values.astype('f8')), indptr[:-1]),
                                   10000, rtol=1e-5)
    assert np.isfinite(y.data).all() and y.data.min()>0
    return y, edit


def csr_digest(x):
    parts = hashlib.sha256()
    for arr in (np.array(x.shape,dtype='<i8'), x.indptr, x.indices, x.data):
        parts.update(np.ascontiguousarray(arr).view('u1'))
    return parts.hexdigest()
