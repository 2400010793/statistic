"""Post-hoc prediction diagnostics. No target labels, no new submissions."""
from pathlib import Path
import json
import anndata as ad
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/results/initial_model'
base=ad.read_h5ad(OUT/'copy_last_E10.5.h5ad').X
pred=ad.read_h5ad(OUT/'ridge_type_shift_E10.5.h5ad').X
fit=np.load(OUT/'fit_parameters.npz')
with h5py.File(ROOT/'data/raw/T1/E9.5_RNA.h5ad') as f:
    names=f['obs/celltype/categories'].asstr()[:]
    codes=f['obs/celltype/codes'][:]
    sampled=names[codes[fit['sampled_source_indices']]]
lookup={k:i for i,k in enumerate(fit['types'])}
velocity=fit['velocities'][[lookup[k] for k in sampled]].astype(np.float32)
raw=base+velocity
assert np.array_equal(np.maximum(raw,0),pred)
created=(base==0)&(pred>0)
features=np.argsort(base.var(axis=0))[-200:]
def covariance_parts(x):
    x=x[:,features].astype(float)
    center=x.mean(0)
    total=(x-center).T@(x-center)/len(x)
    within=np.zeros_like(total)
    for k in np.unique(sampled):
        z=x[sampled==k]; z=z-z.mean(0)
        within+=z.T@z/len(x)
    return total,within,total-within
covs={key:covariance_parts(x) for key,x in [('base',base),('before_clip',raw),('after_clip',pred)]}
cov_report={}
for key in ['before_clip','after_clip']:
    cov_report[key]={part:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20)) for part,a,b in zip(['total','within_type','between_type'],covs[key],covs['base'])}

# Same gene pairs and cells for all three arrays. Describes alteration, not error.
rng=np.random.default_rng(20261115)
i=rng.integers(0,base.shape[1],20000); j=rng.integers(0,base.shape[1],20000)
keep=i!=j; i,j=i[keep],j[keep]
profiles={}
for name,x in [('base',base),('before_clip',raw),('after_clip',pred)]:
    profiles[name]=np.concatenate([np.sqrt(np.abs(x[:,i[q:q+500]]-x[:,j[q:q+500]])).mean(0) for q in range(0,len(i),500)])
profile_changes={name:float(np.mean((profiles[name]-profiles['base'])**2)) for name in ['before_clip','after_clip']}
scores=json.loads((OUT/'score_comparison.json').read_text())['rows']
weights={'de_score':.25,'de_direction':.25,'mmd_u':.30,'variogram':.20}
contribution={k:(scores[1]['metrics'][k]-scores[0]['metrics'][k])*w for k,w in weights.items()}
report={
    'scope':'Post-hoc diagnostics of the two submitted predictions; no E10.5 measured data. Changes relative to baseline are NOT target errors.',
    'weighted_score_contributions':contribution,
    'baseline_zero_fraction':float(np.mean(base==0)), 'prediction_zero_fraction':float(np.mean(pred==0)),
    'zero_to_positive_fraction_of_all_entries':float(created.mean()),
    'zero_to_positive_fraction_of_original_zeros':float(created.sum()/np.sum(base==0)),
    'new_positive_value_quantiles':dict(zip(['median','p90','p99'],np.quantile(pred[created],[.5,.9,.99]).tolist())),
    'mean_sum_log_expression':{k:float(x.sum(1).mean()) for k,x in [('base',base),('before_clip',raw),('after_clip',pred)]},
    'clipping_mean_sum_correction':float((pred-raw).sum(1).mean()),
    'covariance_relative_frobenius_changes':cov_report,
    'covariance_features':'Top 200 genes by variance in baseline prediction; population covariance; fixed sampled cell labels.',
    'gene_pair_profile_squared_change_from_baseline':profile_changes,
    'gene_pair_profile_note':'Mean sqrt absolute gene-pair differences; 20,000 draws, excluding identical genes; all 2000 generated cells. Not the official target-based variogram score.',
    'unresolved':['Cannot localize E10.5 errors to cell types or genes without target access or returned stratified metrics.', 'Cannot attribute official variogram decline solely to clipping.', 'Single seed does not establish robustness.']}
(OUT/'mechanism_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(8,4))
vals=list(contribution.values())
ax.barh(['DE recovery','Change direction','Distribution','Gene-pair structure'],vals,color=['#258b78' if v>0 else '#c45555' for v in vals])
for y,v in enumerate(vals): ax.text(v+(.025 if v>0 else -.025),y,f'{v:+.3f}',ha='left' if v>0 else 'right',va='center')
ax.axvline(0,color='black',lw=.8); ax.set(xlim=(-1.45,.9),xlabel='Contribution to overall score difference',title='Small net gain (+0.391): three gains offset by structure loss')
ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(OUT/'score_contributions.png',dpi=180)
print(json.dumps(report,indent=2))
