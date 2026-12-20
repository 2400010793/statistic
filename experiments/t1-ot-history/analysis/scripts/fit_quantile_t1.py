"""Paired shape-only extension of hurdle B using released E8.5/E9.5 data.
Reconstruct B bitwise before adding quantile shape changes. No target truth.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import anndata as ad
import scipy.sparse as sp
from scipy.special import expit, logit
from sklearn.neighbors import NearestNeighbors
from sklearn.isotonic import isotonic_regression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/results/quantile_round5'
OUT.mkdir(parents=True,exist_ok=True)
INITIAL=ROOT/'analysis/results/initial_model'
Q=np.array([.05,.10,.25,.50,.75,.90,.95])
PLAN={'seed':20261115,'round':5,'target':'E10.5',
 'models':{'hurdle_quantile':{'architecture':'Paired hurdle B support and mean; shrunken monotone positive quantile shape extrapolation; same source cells and composition'}},
 'quantile_grid':Q.tolist(),'min_positive_per_stage':50,
 'quantile_estimator':'inverted_cdf: empirical pinball minimizer',
 'quantile_loss':'Empirical pinball per stage; ridge on log-quantile drift with B gene lambda; isotonic projection of future log quantiles',
 'shape_mapping':'Monotone piecewise linear map in log positive expression; boundary ratios; equal source knots pooled by mean future log quantile',
 'isolation':'Reproduce B bitwise first. Same raw positive values including neighbor activations, zeros, target positive mean, cells, composition and row normalization. Only positive distribution shape differs. Recenter mapped positives to B target positive mean before row normalization.',
 'fallback':'Either training stage fewer than 50 positives, zero lambda, identical stage quantiles, or no output positives: exact B positive branch.',
 'scope':'Exploratory candidate following 8 P2 scores, fixed before its own evaluation. No E10.5 access. Same original seed, not a seed replication.',
 'limitations':['Positive mean is matched before row normalization only.', 'Recentring and cell normalization do not preserve exact forecast quantiles.', 'Final row normalization can alter correlations and positive ranks.', 'Cell observations are not independent embryos.', 'Two observed times cannot identify whether quantile trends continue.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')

def map_positive(x,qearly,qlate,lam):
    if lam==0 or np.array_equal(qearly,qlate):
        return x.copy(),np.log(qlate),False
    log_late=np.log(qlate)
    proposed=log_late+lam*(log_late-np.log(qearly))
    fitted=isotonic_regression(proposed,increasing=True)
    ux,inverse=np.unique(log_late,return_inverse=True)
    uy=np.bincount(inverse,weights=fitted)/np.bincount(inverse)
    lx=np.log(x)
    ly=np.interp(lx,ux,uy)
    below=lx<ux[0]; above=lx>ux[-1]
    ly[below]=lx[below]+uy[0]-ux[0]
    ly[above]=lx[above]+uy[-1]-ux[-1]
    return np.exp(ly),fitted,bool(np.any(np.diff(proposed)<0))

# Boundary checks verify identity and monotonicity without future labels.
x=np.array([.1,.2,.4,1.,3.,5.])
qa=np.array([.2,.3,.5,.8,1.,1.2,1.5]); qb=np.array([.1,.2,.4,.7,1.,2.,4.])
assert np.array_equal(map_positive(x,qa,qb,0)[0],x)
assert np.array_equal(map_positive(x,qb,qb,.4)[0],x)
assert np.all(np.diff(map_positive(x,qa,qb,.4)[0])>=0)
assert np.all(np.diff(map_positive(x,np.ones(7),np.ones(7)*2,.4)[0])>=0)

def shape_adjust(raw,bvalues,target_a,lam_a,E,L,celltype):
    values=bvalues.copy(); ng=raw.shape[1]
    q0=np.full((ng,len(Q)),np.nan,dtype=np.float32)
    q1=q0.copy(); qf=q0.copy(); used=np.zeros(ng,dtype=bool)
    eligible=crossings=0
    for g in np.flatnonzero(lam_a>0):
        e=E.data[E.indptr[g]:E.indptr[g+1]]; e=e[e>0]
        l=L.data[L.indptr[g]:L.indptr[g+1]]; l=l[l>0]
        if min(len(e),len(l))<50: continue
        eligible+=1
        qe=np.quantile(e,Q,method='inverted_cdf').astype(np.float64)
        ql=np.quantile(l,Q,method='inverted_cdf').astype(np.float64)
        q0[g]=qe; q1[g]=ql
        pos=raw[:,g]>0
        mapped,fitted,crossed=map_positive(raw[pos,g].astype(np.float64),qe,ql,float(lam_a[g]))
        qf[g]=np.exp(fitted); crossings+=crossed
        if not pos.any() or np.array_equal(qe,ql): continue
        mapped*=target_a[g]/mapped.mean()
        values[pos,g]=mapped.astype(np.float32)
        used[g]=True
    assert np.array_equal(values==0,bvalues==0)
    return values,(q0,q1,qf,used,lam_a),{'celltype':celltype,
        'eligible_training_genes':eligible,'shape_mapped_output_genes':int(used.sum()),
        'quantile_crossings_repaired':crossings,
        'pre_normalization_mean_absolute_change_vs_B':float(np.mean(np.abs(values-bvalues)))}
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
models = {'hurdle_quantile': Xbase.copy()}
reference_b = np.asarray(ad.read_h5ad(ROOT/'analysis/results/hurdle_round3/hurdle_knn_E10.5.h5ad').X)
early = ad.read_h5ad(ROOT/'data/raw/T1/E8.5_RNA.h5ad')
assert early.var_names.equals(base.var_names)
early_source = sp.csr_matrix(early.X)
early_labels = early.obs['celltype'].astype(str).to_numpy()
quantile_parameters = []
shape_diagnostics = []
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
    for name, values in [('hurdle_quantile',altered)]:
        positive_count=(values>0).sum(0)
        current_a=np.divide(values.sum(0,dtype=np.float64),positive_count,out=np.zeros_like(a1),where=positive_count>0)
        scale=np.divide(target_a,current_a,out=np.ones_like(a1),where=current_a>0)
        if name=='positive_ridge':
            scale=np.exp(drift_a)
        raw = values.copy()
        values*=scale.astype(np.float32)
        b_before_norm = values.copy()
        b_linear=np.expm1(values.astype(np.float64))
        b_linear*=10000/b_linear.sum(1,keepdims=True)
        b_reconstructed=np.log1p(b_linear).astype(np.float32)
        assert np.array_equal(b_reconstructed,reference_b[ix]), 'B reproduction must be bitwise exact'
        values, qpars, diagnostic = shape_adjust(raw, values, target_a, lam_a,
            early_source[early_labels==c].tocsc(), source[labels==c].tocsc(), str(c))
        quantile_parameters.append(qpars)
        diagnostic['B_bitwise_reproduced'] = True
        diagnostic['pre_normalization_positive_mean_max_abs_difference_vs_B'] = float(np.max(np.abs(values.sum(0,dtype=np.float64)-b_before_norm.sum(0,dtype=np.float64))/np.maximum(target_count,1)))
        linear=np.expm1(values.astype(np.float64))
        linear*=10000/linear.sum(1,keepdims=True)
        models[name][ix]=np.log1p(linear).astype(np.float32)
        diagnostic['post_normalization_positive_mean_max_abs_difference_vs_B'] = float(np.max(np.abs(models[name][ix].sum(0,dtype=np.float64)-reference_b[ix].sum(0,dtype=np.float64))/np.maximum(target_count,1)))
        shape_diagnostics.append(diagnostic)
    parameters.append((lam,drift_p,drift_a,target_count))
    type_results.append({'celltype':str(c),'n_output':n,'lambda_type':lam,'eligible_genes':int(eligible.sum()),
                         'activated_entries':activated,'deactivated_entries':deactivated})
    print(str(c),type_results[-1],flush=True)
    del W,neighbor_mean,neighbor_p,neighbor_positive

values=models['hurdle_quantile']
assert np.isfinite(values).all() and values.min()>=0
assert np.array_equal(values==0,reference_b==0)
unshared=~np.isin(row_labels,stats['shared_types'])
assert np.array_equal(values[unshared],Xbase[unshared])
invsum=np.expm1(values.astype(np.float64)).sum(1)
assert np.allclose(invsum[~unshared],10000,rtol=1e-6)
np.savez_compressed(OUT/'fit_parameters.npz',types=stats['shared_types'],quantile_grid=Q,
    quantiles_early=np.array([p[0] for p in quantile_parameters]),
    quantiles_late=np.array([p[1] for p in quantile_parameters]),
    quantiles_future_before_mean_recenter=np.array([p[2] for p in quantile_parameters]),
    shape_mapped_gene_mask=np.array([p[3] for p in quantile_parameters]),
    lambda_gene=np.array([p[4] for p in quantile_parameters]),
    sampled_source_indices=old['sampled_source_indices'])
name='hurdle_quantile'; dest=OUT/f'{name}_E10.5.h5ad'
output=ad.AnnData(X=values,obs=base.obs.copy(),var=base.var.copy())
output.write_h5ad(dest,compression='gzip',compression_opts=1)
check=ad.read_h5ad(dest)
assert check.var_names.equals(base.var_names) and check.shape==base.shape and len(check.obs.columns)==0
assert np.array_equal(check.X,values)
features=np.argsort(Xbase.var(0))[-200:]
corr_b=np.corrcoef(reference_b[:,features],rowvar=False)
correlation_change=float(np.linalg.norm(np.corrcoef(values[:,features],rowvar=False)-corr_b)/np.linalg.norm(corr_b))
# Fixed sampled gene pairs; descriptive differences from B, not official target error.
rng=np.random.default_rng(20261115)
pairs=rng.integers(0,values.shape[1],size=(20000,2))
variograms=[]
for array in [reference_b,values]:
    parts=[]
    for first in range(0,len(pairs),500):
        p=pairs[first:first+500]
        parts.append(np.sqrt(np.abs(array[:,p[:,0]]-array[:,p[:,1]])).mean(0))
    variograms.append(np.concatenate(parts))
diagnostics={'zero_support_bitwise_equal_B':True,'zero_fraction':float(np.mean(values==0)),
    'base_cells_and_order_equal_B':True,'B_bitwise_reproduction_all_shared_types':True,
    'mean_absolute_change_vs_B':float(np.mean(np.abs(values-reference_b))),
    'max_absolute_change_vs_B':float(np.max(np.abs(values-reference_b))),
    'relative_top200_correlation_change_vs_B':correlation_change,
    'sampled_variogram_MSE_vs_B_NOT_official_error':float(np.mean((variograms[1]-variograms[0])**2)),
    'inverse_log_sum_min_max':[float(invsum.min()),float(invsum.max())],
    'max_log1p_expression':float(values.max()),'official_evaluation':'not_submitted'}
manifest={**PLAN,'files':{name:{'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}},
 'diagnostics':{name:diagnostics},'type_parameters':shape_diagnostics,
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
 ROOT/'data/raw/T1/E8.5_RNA.h5ad',ROOT/'data/raw/T1/E9.5_RNA.h5ad',
 INITIAL/'copy_last_E10.5.h5ad',ROOT/'analysis/results/hurdle_round3/hurdle_knn_E10.5.h5ad',
 ROOT/'analysis/results/data_patterns/gene_patterns.npz',ROOT/'analysis/results/data_patterns/training_patterns.json',
 ROOT/'analysis/results/update_round2/fit_parameters.npz']}}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
axs[0].bar([r['celltype'] for r in shape_diagnostics],[r['shape_mapped_output_genes'] for r in shape_diagnostics])
axs[0].tick_params(axis='x',rotation=70);axs[0].set_ylabel('Genes receiving positive-shape mapping')
axs[1].scatter(variograms[0],variograms[1],s=2,alpha=.3)
mx=max(float(variograms[0].max()),float(variograms[1].max()));axs[1].plot([0,mx],[0,mx],'k--',lw=1)
axs[1].set_xlabel('B: gene-pair mean sqrt absolute difference');axs[1].set_ylabel('Quantile candidate: same statistic')
fig.suptitle('Paired distribution diagnostics; no future accuracy measured')
fig.tight_layout();fig.savefig(OUT/'local_diagnostics.png',dpi=160);plt.close(fig)
print(json.dumps(diagnostics,indent=2),flush=True)
