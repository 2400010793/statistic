"""Two follow-up ablations, selected after round-1 P2 feedback.

No measured E10.5 data. Hold sampled cells/composition fixed. Fit centered
PCA on 1500 cells from each released training stage, over ALL 32285 genes.
Use full-stage type means from the prior fit. Models fixed before scoring:
  ridge_quarter: alpha=3, lambda=.25, no projection;
  pca20_half: alpha=1, lambda=.5, rank-20 projection of the type mean delta.
The latter solves min_v ||delta-v||^2+||v||^2 subject to v in PCA span.
"""
from pathlib import Path
import hashlib
import json
import importlib.metadata
import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA

ROOT=Path(__file__).resolve().parents[2]
INITIAL=ROOT/'analysis/results/initial_model'
OUT=ROOT/'analysis/results/update_round2'
OUT.mkdir(parents=True,exist_ok=True)
PLAN={'stage':'E10.5','seed':20261115,'round':2,
      'selection':'Two ablations fixed before round-2 scoring; informed by round-1 validation feedback. Not an independent test.',
      'models':{'ridge_quarter':{'lambda':.25,'rank':None,'architecture':'Type-mean ridge shift alpha=3 lambda=0.25; fixed E9.5 composition'},
                'pca20_half':{'lambda':.5,'rank':20,'architecture':'Training-PCA rank20 type-mean ridge shift alpha=1 lambda=0.5; fixed E9.5 composition'}},
      'pca':{'n_cells_per_stage':1500,'n_genes':32285,'center':True,'scale_genes':False,'svd_solver':'randomized','seed':20261115},
      'loss':'||delta-v||^2 + alpha*||v||^2; v restricted to PCA span for pca20_half'}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
base=ad.read_h5ad(INITIAL/'copy_last_E10.5.h5ad')
oldfit=np.load(INITIAL/'fit_parameters.npz')
delta=oldfit['velocities']*2
rng=np.random.default_rng(PLAN['seed'])
samples=[]; pca_indices={}
for stage in ['E8.5','E9.5']:
    source=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad')
    assert source.var_names.equals(base.var_names)
    ix=np.sort(rng.choice(source.n_obs,1500,replace=False))
    samples.append(sp.csr_matrix(source.X)[ix].toarray())
    pca_indices[stage]=ix
    if stage=='E9.5':
        ct=source.obs['celltype'].astype(str).to_numpy()[oldfit['sampled_source_indices']]
    del source
training=np.concatenate(samples); del samples
pca=PCA(n_components=20,svd_solver='randomized',random_state=PLAN['seed'])
pca.fit(training); del training
V=pca.components_.astype(float)
assert np.allclose(V@V.T,np.eye(20),atol=1e-5)
projected=(delta@V.T)@V
lookup={k:i for i,k in enumerate(oldfit['types'])}
row_codes=np.array([lookup[k] for k in ct])
np.savez_compressed(OUT/'fit_parameters.npz',components=pca.components_,center=pca.mean_,
                    types=oldfit['types'],full_delta=delta,projected_delta=projected,
                    early_pca_indices=pca_indices['E8.5'],late_pca_indices=pca_indices['E9.5'],
                    sampled_source_indices=oldfit['sampled_source_indices'])
meta={**PLAN,'files':{},'diagnostics':{},'explained_variance_ratio_sum':float(pca.explained_variance_ratio_.sum()),
      'type_delta_projection_retained_energy':{str(k):float(np.sum(projected[i]**2)/np.sum(delta[i]**2)) if np.sum(delta[i]**2)>0 else None for i,k in enumerate(oldfit['types'])},
      'versions':{k:importlib.metadata.version(k) for k in ['anndata','numpy','scipy','scikit-learn']}}
for name,d in [('ridge_quarter',delta),('pca20_half',projected)]:
    raw=base.X+(.25 if name=='ridge_quarter' else .5)*d[row_codes].astype(np.float32)
    values=np.maximum(raw,0).astype(np.float32)
    assert np.isfinite(values).all() and np.min(values)>=0
    assert np.array_equal(values[np.all(delta[row_codes]==0,axis=1)],base.X[np.all(delta[row_codes]==0,axis=1)])
    result=ad.AnnData(X=values,obs=base.obs.copy(),var=base.var.copy())
    dest=OUT/f'{name}_E10.5.h5ad'
    result.write_h5ad(dest,compression='gzip',compression_opts=1)
    check=ad.read_h5ad(dest)
    assert check.var_names.equals(base.var_names) and check.shape==base.shape and len(check.obs.columns)==0
    assert np.array_equal(check.X,values)
    meta['files'][name]={'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}
    meta['diagnostics'][name]={'zero_fraction':float(np.mean(values==0)),
        'negative_clipping_fraction':float(np.mean(raw<0)),
        'mean_absolute_change_from_base':float(np.mean(np.abs(values-base.X))),
        'new_positive_fraction_of_original_zeros':float(np.sum((base.X==0)&(values>0))/np.sum(base.X==0)),
        'log_scale_sum_ratio_to_base':float(values.sum(1).mean()/base.X.sum(1).mean())}
    print(name,meta['diagnostics'][name],flush=True)
(OUT/'run_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
print('PCA explained variance',meta['explained_variance_ratio_sum'],flush=True)
