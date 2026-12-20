"""Audit saved OT geometry and realized decoder motion; no held-out data."""
from pathlib import Path
import json, hashlib
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/results/architecture_round4'
model=joblib.load(OUT/'fitted_neural_flow.joblib')
gen=np.load(OUT/'generation_parameters.npz')
V=model['pca_components']
z={}; labels={}
for stage in ['E8.5','E9.5']:
    a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad')
    z[stage]=np.asarray(sp.csr_matrix(a.X)@V.T)
    labels[stage]=a.obs['celltype'].astype(str).to_numpy()
    del a

def variance_trace(x): return float(np.var(x,axis=0).sum())
def summarize(x):
    return {'mean':float(np.mean(x)),'median':float(np.median(x)),
            'p10':float(np.quantile(x,.1)),'p90':float(np.quantile(x,.9))}
ot=[]
for c,p in model['pairs'].items():
    early=z['E8.5'][p['early_indices']]; late=z['E9.5'][p['late_indices']]
    ancestor=p['ancestor']; velocity=p['velocity']
    radial=late-late.mean(0)
    centered_v=velocity-velocity.mean(0)
    radial_gain=float(np.sum(centered_v*radial)/np.sum(radial**2))
    ot.append({'celltype':c,'early_variance_trace':variance_trace(early),
        'ancestor_variance_trace':variance_trace(ancestor),'late_variance_trace':variance_trace(late),
        'ancestor_to_early_variance_ratio':variance_trace(ancestor)/variance_trace(early),
        'centered_velocity_radial_regression_slope':radial_gain,
        'mean_shift_norm':float(np.linalg.norm(velocity.mean(0))),
        'individual_velocity_norm':summarize(np.linalg.norm(velocity,axis=1))})
report={'scope':'Training geometry and saved prediction diagnostics, NOT E10.5 accuracy.',
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'ot':ot,'decoder':{}}
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
for name,key in [('neural_ot','uniform_source_indices'),('neural_ot_growth','growth_source_indices')]:
    a=ad.read_h5ad(OUT/f'{name}_E10.5.h5ad')
    actual=np.asarray(a.X@V.T)
    src=gen[key]; idx=np.searchsorted(gen['union_source_indices'],src)
    assert np.array_equal(gen['union_source_indices'][idx],src)
    wanted=gen['future_latent'][idx]; original=z['E9.5'][src]
    donor=z['E9.5'][gen['donor_indices'][idx]]
    keep=np.isin(labels['E9.5'][src],model['types'])
    d=wanted-original; realized=actual-original
    dn=np.linalg.norm(d,axis=1); rn=np.linalg.norm(realized,axis=1)
    cosine=np.sum(d*realized,axis=1)/np.maximum(dn*rn,1e-12)
    errors=np.linalg.norm(actual-wanted,axis=1)
    donor_errors=np.linalg.norm(donor-wanted,axis=1)
    record={'n_shared_rows':int(keep.sum()),'wanted_motion_norm':summarize(dn[keep]),
       'realized_motion_norm':summarize(rn[keep]),'direction_cosine':summarize(cosine[keep]),
       'opposite_motion_fraction':float(np.mean(cosine[keep]<0)),
       'decoder_error_over_wanted_motion':summarize(errors[keep]/dn[keep]),
       'fraction_decoding_closer_than_donor':float(np.mean(errors[keep]<donor_errors[keep])),
       'fraction_decoding_closer_than_original':float(np.mean(errors[keep]<dn[keep])),
       'decoder_error_norm':summarize(errors[keep]),'by_type':[]}
    for c in model['types']:
        m=labels['E9.5'][src]==c
        record['by_type'].append({'celltype':c,'n':int(m.sum()),
          'mean_direction_cosine':float(cosine[m].mean()),
          'median_error_over_motion':float(np.median(errors[m]/dn[m]))})
    report['decoder'][name]=record
    if name=='neural_ot':
        axs[1].scatter(dn[keep],errors[keep],s=7,alpha=.4)
        lim=max(dn[keep].max(),errors[keep].max());axs[1].plot([0,lim],[0,lim],'k--',lw=1)
    print(name,json.dumps({k:v for k,v in record.items() if k!='by_type'}),flush=True)
axs[0].bar([r['celltype'] for r in ot],[r['ancestor_to_early_variance_ratio'] for r in ot])
axs[0].set_ylabel('OT ancestor variance / early variance');axs[0].tick_params(axis='x',rotation=70)
axs[1].set_xlabel('Planned motion in PCA20');axs[1].set_ylabel('Final decoding error in PCA20')
fig.suptitle('Internal consistency diagnostics; not forecast accuracy')
fig.tight_layout();fig.savefig(OUT/'geometry_audit.png',dpi=160);plt.close(fig)
(OUT/'geometry_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('OT variance ratios:',[(r['celltype'],round(r['ancestor_to_early_variance_ratio'],3)) for r in ot],flush=True)
