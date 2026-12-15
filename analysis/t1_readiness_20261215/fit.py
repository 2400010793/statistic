"""Freeze all early-only predictions before any target-stage evaluation."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from core import (HERE, K, SEED, P, ARMS, SEEDS, assign, norm, read_stage, annotations,
                  group_means, count_groups, draw, transform, csr_digest, sha, save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--early', required=True, type=Path, help='Directory containing the two original training files')
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    work = out/'private'
    work.mkdir()
    paths = [args.early/f'E{t}_RNA.h5ad' for t in ('8.5','9.5')]
    source = {p.name:sha(p) for p in paths+[args.panel]}
    files = {p:sha(HERE/p) for p in ('fit.py','core.py','protocol.md')}
    x8, l8, info8 = read_stage(paths[0],args.panel)
    x9, l9, info9 = read_stage(paths[1],args.panel)
    rng = np.random.default_rng(SEED)
    ids = [rng.choice(x.shape[0],1500,replace=False) for x in (x8,x9)]
    train = np.vstack([norm(x[ix]) for x,ix in zip((x8,x9),ids)])
    pca = PCA(20,svd_solver='randomized',random_state=SEED).fit(train)
    km = KMeans(K,n_init=10,random_state=SEED).fit(pca.transform(train))
    del train
    g8,g9 = [assign(x,pca,km) for x in (x8,x9)]
    a,b = group_means(x8,g8),group_means(x9,g9)
    del x8
    n8,n9 = count_groups(g8),count_groups(g9)
    ix = np.stack([draw(g9,seed) for seed in SEEDS])
    band_ix = np.random.default_rng(20261210).choice(len(g9),1000,replace=False)
    bw = float(np.median(pdist(pca.transform(x9[band_ix]),'sqeuclidean')))
    np.savez_compressed(out/'sampling.npz',sources=ix,source_groups=g9[ix],bandwidth_indices=band_ix,
                        training8=ids[0],training9=ids[1])
    np.savez(work/'model.npz',pca_mean=pca.mean_,components=pca.components_,centers=km.cluster_centers_,
             early=a,middle=b,groups=g9)
    audit = dict(scope='Only two early measurements. Retrospective fixed-step analysis.',
                 input_hashes=source,code=files,source_seeds=SEEDS,steps=ARMS,group_seed=SEED,
                 stages={'E8.5':info8,'E9.5':info9},counts={'E8.5':n8.tolist(),'E9.5':n9.tolist()},
                 by_cluster={'E8.5':annotations(l8,g8),'E9.5':annotations(l9,g9)},
                 explained_variance_ratio=float(pca.explained_variance_ratio_.sum()),
                 bandwidth_squared=bw,versions={v:version(v) for v in ('numpy','scipy','anndata','scikit-learn','threadpoolctl')},
                 python=sys.version.split()[0],arm_digests={},full_source_variance={})
    # The N x P view returned by randomized SVD has a different stride from
    # a reloaded array. Use exactly the evaluator's contiguous components and
    # translation for BOTH source and target distribution metrics.
    packed = np.ascontiguousarray(pca.components_).T
    offset = pca.mean_.reshape(1,-1) @ packed
    print('Early grouping and 12 source pools frozen.',flush=True)
    for arm,step in ARMS.items():
        y,edit = transform(x9,g9,a,b,step)
        full = group_means(y,g9)
        energy = np.add.reduceat(np.square(y.data,dtype='f8'),y.indptr[:-1])
        var = (np.bincount(g9,weights=energy)-n9*(full**2).sum(1))/(P*(n9-1))
        assert (var>0).all()
        pool_means = np.stack([group_means(y[rows],g9[rows]) for rows in ix])
        np.savez(work/f'{arm}.npz',means=pool_means,full=full,variance=var,
                 edit_rms=np.sqrt(edit[ix].mean(1)),projected=y@packed-offset)
        audit['arm_digests'][arm] = csr_digest(y)
        audit['full_source_variance'][arm] = var.tolist()
        print('Frozen', arm,flush=True)
        del y,pool_means
    audit['frozen_hashes'] = {str(f.relative_to(out)):sha(f) for f in [out/'sampling.npz',*sorted(work.glob('*.npz'))]}
    assert all(source[p.name]==sha(p) for p in paths+[args.panel])
    save(out/'fit.json',audit)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
