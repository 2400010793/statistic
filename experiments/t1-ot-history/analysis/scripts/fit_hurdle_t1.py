"""Training-only, type-conditional hurdle extrapolation and positive-only ablation.

This is adaptive exploratory development after four P2 scores, not a test.
Fit drift in logit detection and log positive-mean with a ridge penalty.
Synthesize using the SAME 2000 E9.5 bootstrap cells as earlier experiments.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import anndata as ad
import scipy.sparse as sp
from scipy.special import expit, logit
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'analysis/results/hurdle_round3'
OUT.mkdir(parents=True, exist_ok=True)
INITIAL = ROOT/'analysis/results/initial_model'
PLAN = {'seed': 20261115, 'round': 3, 'target': 'E10.5',
    'scope': 'Two candidates fixed before round-3 scores; uses released T1 training only.',
    'models': {
        'positive_ridge': {'architecture': 'Type-specific positive-mean log drift; fixed zero support; ridge reliability shrinkage; row inverse-log total 10000; fixed composition'},
        'hurdle_knn': {'architecture': 'Type-specific logit-detection and log-positive-mean ridge drift; PCA20 K15 neighbor-ranked activation; row inverse-log total 10000; fixed composition'}},
    'type_shrinkage': 'lambda_type = 0.5 * max(0,split_delta_correlation_median) * min(n0,n1)/(min(n0,n1)+100)',
    'positive_shrinkage': 'lambda_positive_gene = lambda_type * min(npositive0,npositive1)/(min(npositive0,npositive1)+20)',
    'eligibility': 'Both-stage detection >= 1% and both positive counts >= 5. Otherwise zero drift.',
    'detection_smoothing': 'Jeffreys p=(npositive+0.5)/(n+1); apply logit drift to smoothed bootstrap detection',
    'positive_drift': 'log(a1/a0), where a is mean of supplied log1p expression among positive cells',
    'loss': 'For either transformed moment, minimize (v-delta)^2 + alpha*v^2; alpha=1/lambda-1 gives v=lambda*delta. Zero lambda fixes v=0.',
    'synthesis': 'Keep source positives; deactivate smallest expressions; activate zeros ranked by 15 nearest same-type E9.5 neighbors in prior training-only PCA20. Exclude source itself. Initialize new values from neighbors conditional positive mean; fallback full E9.5 positive mean. Match positive moment before row renormalization.',
    'postprocess': 'Changed shared-type rows only: expm1, rescale to sum 10000, log1p. This preserves zeros but alters exact fitted moments.',
    'composition': 'Same rows and proportions as earlier 2000-cell bootstrap; unshared types unchanged.',
    'limitations': ['Two timepoints cannot validate continuation of trends.',
        'Cell split correlation is descriptive stability, not embryo-level replication.',
        'Neighbor activation is a heuristic, not guaranteed to preserve gene dependence.',
        'Integer activation counts are quantized at the submitted type sample size.',
        'Both models change shrinkage, scale transform and normalization versus old ridge; their mutual difference isolates support adaptation.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN, indent=2)+'\n')
eda = json.loads((ROOT/'analysis/results/data_patterns/training_patterns.json').read_text())
stats = np.load(ROOT/'analysis/results/data_patterns/gene_patterns.npz')
old = np.load(INITIAL/'fit_parameters.npz')
pca = np.load(ROOT/'analysis/results/update_round2/fit_parameters.npz')
base = ad.read_h5ad(INITIAL/'copy_last_E10.5.h5ad')
Xbase = np.asarray(base.X, dtype=np.float32)
late = ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad')
assert late.var_names.equals(base.var_names)
assert np.array_equal(stats['genes'], base.var_names.to_numpy())
source = sp.csr_matrix(late.X)
labels = late.obs['celltype'].astype(str).to_numpy()
row_labels = labels[old['sampled_source_indices']]
assert np.array_equal(source[old['sampled_source_indices']].toarray(), Xbase)
coords = source @ pca['components'].T  # Center cancels in pairwise distances.
models = {name: Xbase.copy() for name in PLAN['models']}
parameters = []
type_results = []
for k, c in enumerate(stats['shared_types']):
    rec = next(r for r in eda['shared_types'] if r['celltype']==c)
    n0, n1 = rec['n_early'], rec['n_late']
    lam = .5*max(0.,rec['split_delta_correlation']['median'])*min(n0,n1)/(min(n0,n1)+100.)
    p0, p1 = stats['detection_early'][k], stats['detection_late'][k]
    m0, m1 = stats['mean_early'][k], stats['mean_late'][k]
    a0 = np.divide(m0,p0,out=np.zeros_like(m0),where=p0>0)
    a1 = np.divide(m1,p1,out=np.zeros_like(m1),where=p1>0)
    minpositive = np.minimum(p0*n0,p1*n1)
    eligible = (p0>=.01)&(p1>=.01)&(minpositive>=5)
    lam_a = lam*minpositive/(minpositive+20)*eligible
    drift_p = lam*(logit((p1*n1+.5)/(n1+1))-logit((p0*n0+.5)/(n0+1)))*eligible
    drift_a = np.zeros_like(m0)
    drift_a[eligible] = lam_a[eligible]*np.log(a1[eligible]/a0[eligible])
    ix = np.flatnonzero(row_labels==c)
    original = Xbase[ix].copy()
    n = len(ix)
    counts = (original>0).sum(0)
    base_a = np.divide(original.sum(0,dtype=np.float64), counts, out=a1.copy(), where=counts>0)
    target_a = base_a*np.exp(drift_a)
    fitted_p = expit(logit((counts+.5)/(n+1))+drift_p)
    # Invert the same smoothing, so zero drift reproduces original counts exactly.
    target_count = np.clip(np.rint(fitted_p*(n+1)-.5),0,n).astype(int)
    target_count[~eligible] = counts[~eligible]
    altered = original.copy()
    ref = np.flatnonzero(labels==c)
    neighbors = NearestNeighbors(n_neighbors=min(16,len(ref)), algorithm='brute').fit(coords[ref])
    near = neighbors.kneighbors(coords[old['sampled_source_indices'][ix]], return_distance=False)
    selected = []
    for j, ids in enumerate(near):
        ids = ref[ids]
        ids = ids[ids!=old['sampled_source_indices'][ix[j]]][:15]
        selected.append(ids)
    rr=np.repeat(np.arange(n),[len(v) for v in selected])
    cc=np.concatenate(selected)
    weights=np.concatenate([np.full(len(v),1/len(v)) for v in selected])
    W=sp.csr_matrix((weights,(rr,cc)),shape=(n,source.shape[0]))
    neighbor_mean=(W@source).toarray()
    nonzero = source.copy()
    nonzero.data=np.ones_like(nonzero.data)
    neighbor_p=(W@nonzero).toarray()
    del nonzero
    neighbor_positive=np.divide(neighbor_mean,neighbor_p,out=np.broadcast_to(a1,(n,len(a1))).copy(),where=neighbor_p>0)
    activated=deactivated=0
    for g in np.flatnonzero(target_count!=counts):
        difference=target_count[g]-counts[g]
        if difference>0:
            candidates=np.flatnonzero(original[:,g]==0)
            # Stable order makes ties deterministic; no outcome-dependent seed search.
            rank=np.argsort(-neighbor_mean[candidates,g],kind='stable')
            chosen=candidates[rank[:difference]]
            altered[chosen,g]=neighbor_positive[chosen,g]
            activated+=len(chosen)
        else:
            candidates=np.flatnonzero(original[:,g]>0)
            chosen=candidates[np.argsort(original[candidates,g],kind='stable')[:-difference]]
            altered[chosen,g]=0
            deactivated+=len(chosen)
    assert np.array_equal((altered>0).sum(0),target_count)
    for name, values in [('positive_ridge',original.copy()),('hurdle_knn',altered)]:
        positive_count=(values>0).sum(0)
        current_a=np.divide(values.sum(0,dtype=np.float64),positive_count,out=np.zeros_like(a1),where=positive_count>0)
        scale=np.divide(target_a,current_a,out=np.ones_like(a1),where=current_a>0)
        if name=='positive_ridge':
            scale=np.exp(drift_a)
        values*=scale.astype(np.float32)
        linear=np.expm1(values.astype(np.float64))
        linear*=10000/linear.sum(1,keepdims=True)
        models[name][ix]=np.log1p(linear).astype(np.float32)
    parameters.append((lam,drift_p,drift_a,target_count))
    type_results.append({'celltype':str(c),'n_output':n,'lambda_type':lam,'eligible_genes':int(eligible.sum()),
                         'activated_entries':activated,'deactivated_entries':deactivated})
    print(str(c),type_results[-1],flush=True)
    del W,neighbor_mean,neighbor_p,neighbor_positive

np.savez_compressed(OUT/'fit_parameters.npz',types=stats['shared_types'],
    lambda_type=np.array([p[0] for p in parameters]),detection_logit_drift=np.array([p[1] for p in parameters]),
    positive_log_mean_drift=np.array([p[2] for p in parameters]),target_counts=np.array([p[3] for p in parameters]),
    sampled_source_indices=old['sampled_source_indices'])
manifest={**PLAN,'files':{},'diagnostics':{},'type_parameters':type_results,
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [INITIAL/'copy_last_E10.5.h5ad',ROOT/'analysis/results/data_patterns/gene_patterns.npz',ROOT/'analysis/results/update_round2/fit_parameters.npz']}}
features=np.argsort(Xbase.var(0))[-200:]
base_cov=np.cov(Xbase[:,features],rowvar=False)
base_corr=np.corrcoef(Xbase[:,features],rowvar=False)
unshared=~np.isin(row_labels,stats['shared_types'])
for name,values in models.items():
    assert np.isfinite(values).all() and values.min()>=0
    assert np.array_equal(values[unshared],Xbase[unshared])
    if name=='positive_ridge': assert np.array_equal(values==0,Xbase==0)
    invsum=np.expm1(values.astype(np.float64)).sum(1)
    assert np.allclose(invsum[~unshared],10000,rtol=1e-6)
    dest=OUT/f'{name}_E10.5.h5ad'
    output=ad.AnnData(X=values,obs=base.obs.copy(),var=base.var.copy())
    output.write_h5ad(dest,compression='gzip',compression_opts=1)
    check=ad.read_h5ad(dest)
    assert check.var_names.equals(base.var_names) and check.shape==base.shape and len(check.obs.columns)==0
    assert np.array_equal(check.X,values)
    manifest['files'][name]={'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}
    manifest['diagnostics'][name]={'zero_fraction':float(np.mean(values==0)),
        'activated_fraction_all_entries':float(np.mean((Xbase==0)&(values>0))),
        'deactivated_fraction_all_entries':float(np.mean((Xbase>0)&(values==0))),
        'mean_absolute_change':float(np.mean(np.abs(values-Xbase))),
        'inverse_log_sum_min_max':[float(invsum.min()),float(invsum.max())],
        'top200_covariance_relative_change':float(np.linalg.norm(np.cov(values[:,features],rowvar=False)-base_cov)/np.linalg.norm(base_cov)),
        'top200_correlation_relative_change':float(np.linalg.norm(np.corrcoef(values[:,features],rowvar=False)-base_corr)/np.linalg.norm(base_corr))}
    print(name,manifest['diagnostics'][name],flush=True)
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
# These measure changes relative to E9.5, NOT accuracy on E10.5.
oldpred=ad.read_h5ad(INITIAL/'ridge_type_shift_E10.5.h5ad').X
names=['Bootstrap','Mean shift','Positive only','Hurdle + KNN']
arrays=[Xbase,oldpred,models['positive_ridge'],models['hurdle_knn']]
fig,axs=plt.subplots(1,2,figsize=(10,4))
axs[0].bar(names,[100*np.mean(v==0) for v in arrays]);axs[0].set_ylabel('Zero entries (%)');axs[0].set_ylim(0,100)
axs[1].bar(names,[np.linalg.norm(np.corrcoef(v[:,features],rowvar=False)-base_corr)/np.linalg.norm(base_corr) for v in arrays]);axs[1].set_ylabel('Relative correlation change vs bootstrap')
for ax in axs: ax.tick_params(axis='x',rotation=20)
fig.suptitle('Distribution diagnostics; smaller changes do not imply better prediction')
fig.tight_layout();fig.savefig(OUT/'local_diagnostics.png',dpi=180);plt.close(fig)
