"""Preserve official-best realized PCA states while adding reliable gene detail."""
from pathlib import Path
import json,hashlib
import numpy as np
import anndata as ad
import joblib
from protected_residual_decoder import protected_decode
from expanded_protection_core import fit_protection,fit_expanded_axis
import scipy.sparse as sp

ROOT=Path(__file__).resolve().parents[2];R=ROOT/'analysis/results';OUT=R/'expanded_protection_round36';NAME='neural_expanded_protected_axis'
def read(p):return json.loads(p.read_text())
assert read(OUT/'validation_results.json')['protected_gate_passed']
assert all(read(OUT/f'{m}_results.json')['passed'] for m in ['null','sensitivity','metric_alignment'])
PLAN={'scope':'Single local candidate for one future exploratory evaluation; no score API call in this script.',
'architecture':'Freeze original best neural prediction. Protect the50D union of its PCA20 and latest-stage PCA30; fit reliable gene residual in the remaining subspace, and make a constrained log-count correction.',
'objective':'Same protected decoder: squared residual-axis target error plus.1 expression trust penalty, equality constraints on all50 realized coordinates, positive support and total10000 preserved. Fixed unchanged-output fallback on numerical failure.',
'target':'Source axis coordinate plus.5 times historical reliable residual length; .5 is the existing conservative amplitude assumption.',
'rare_type_rule':'No new correction if either fitting stage has fewer than64 cells; all types follow this same rule.',
'fixed':['Original neural parameters and decoded per-cell PCA20 states','Source2000 cells and original composition','Original donor/zero support','Latest-stage PCA30 fit once with a fixed2000-cell sample, no component-count search','Reliability formula and.5 amplitude fixed'],
'limits':['Known late-stage covariance does not identify future covariance.','Stage association is not causal pseudotime or validation of extrapolation.','No embryo-level or E10.5 target data.','This is not a promise of improved official score.']}
(OUT/'candidate_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
model=joblib.load(R/'architecture_round4/fitted_neural_flow.joblib');V=model['pca_components'];par=np.load(R/'shared_gene_axis_round34/forecast_parameters.npz');src=par['source_indices'];selected=par['selected']
best=ad.read_h5ad(R/'decoder_round6/neural_ot_decode_E10.5.h5ad');datasets=[ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad') for stage in ['E8.5','E9.5']];X=[sp.csr_matrix(a.X) for a in datasets];alllabels=[a.obs['celltype'].astype(str).to_numpy() for a in datasets];labels=alllabels[1][src]
protection=fit_protection(X[1],V,seed=2026111706);Q=protection['basis'];joblib.dump(protection,OUT/'candidate_protection.joblib',compress=3)
axes={}
for k,c in enumerate(model['types']):
    ei=np.flatnonzero(alllabels[0]==c);li=np.flatnonzero(alllabels[1]==c);axes[c]=fit_expanded_axis(X[0][ei],X[1][li],Q,seed=2026111801+k);axes[c]['early_indices']=ei;axes[c]['late_indices']=li
selected=selected&np.isin(labels,[c for c,h in axes.items() if h['enabled']]);values=best.X.copy();unique,first,inverse=np.unique(src,return_index=True,return_inverse=True);source=X[1][unique].toarray();optim=[];rows=[];corrected_targets=np.full(len(src),np.nan)
for c in model['types']:
    axis=axes[c];ix=np.flatnonzero(labels==c);type_stats=[]
    if not axis['enabled']:
        rows.append({'celltype':c,'enabled':False,'n_output':len(ix),'reason':axis['fallback_rule']});continue
    for j,r in enumerate(first):
        if labels[r]!=c:continue
        target=float(source[j]@axis['axis']+.5*axis['length']);pred,d=protected_decode(best.X[r],Q,axis['axis'],target);values[inverse==j]=pred;corrected_targets[inverse==j]=target;rec={'type':c,'source_index':int(src[r]),**d};optim.append(rec);type_stats.append(rec)
    delta=values[ix].astype(float)-best.X[ix];dz=delta@Q.T
    rows.append({'celltype':c,'enabled':True,'n_output':len(ix),'axis_length':axis['length'],'max_PCA_change':float(np.max(abs(dz))),'mean_cell_gene_change':float(np.linalg.norm(delta,axis=1).mean()),'converged':sum(r['converged'] for r in type_stats),'accepted':sum(r['accepted'] for r in type_stats),'unique_cells':len(type_stats)})
    print(json.dumps(rows[-1]),flush=True)
assert np.array_equal(values[~selected],best.X[~selected]) and np.array_equal(values>0,best.X>0)
assert sum(d['accepted'] for d in optim)>=.95*len(optim)
assert values.dtype==np.float32 and np.isfinite(values).all() and values.min()>=0
norms=np.expm1(values.astype(float)).sum(1);assert np.allclose(norms,10000,rtol=1e-6)
coords_before=best.X.astype(float)@Q.T;coords_after=values.astype(float)@Q.T;error=float(np.max(abs(coords_after-coords_before)));assert error<=1e-5
dest=OUT/f'{NAME}_E10.5.h5ad';result=ad.AnnData(X=values,obs=best.obs.copy(),var=best.var.copy());result.write_h5ad(dest,compression='gzip',compression_opts=1);check=ad.read_h5ad(dest);panel=read(ROOT/'panels/index.json')['T1:val']
assert np.array_equal(check.X,values) and check.var_names.tolist()==(ROOT/'panels'/panel['genes_file']).read_text().splitlines() and panel['min_cells']<=check.n_obs<=panel['max_cells'] and len(check.obs.columns)==0
np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,selected=selected,best_realized_pca=coords_before,protected_realized_pca=coords_after,axis_targets=corrected_targets)
joblib.dump(axes,OUT/'candidate_axis_fits.joblib',compress=3)
diag={'shape':list(values.shape),'changed_rows':int(np.any(values!=best.X,axis=1).sum()),'frozen_output_rows':int((~selected).sum()),'protected_dimensions':len(Q),'unique_optimized':len(optim),'converged':sum(d['converged'] for d in optim),'accepted':sum(d['accepted'] for d in optim),'max_realized_PCA_change':error,'max_gene_change':float(np.max(abs(values-best.X))),'row_sum_range':[float(norms.min()),float(norms.max())]}
inputs=[R/'decoder_round6/neural_ot_decode_E10.5.h5ad',R/'architecture_round4/fitted_neural_flow.joblib',ROOT/'analysis/scripts/expanded_protection_core.py',ROOT/'data/raw/T1/E8.5_RNA.h5ad',R/'shared_gene_axis_round34/forecast_parameters.npz',ROOT/'data/raw/T1/E9.5_RNA.h5ad',ROOT/'analysis/scripts/protected_residual_decoder.py']
manifest={**PLAN,'models':{NAME:{'architecture':PLAN['architecture']}},'files':{NAME:{'path':str(dest),'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}},'diagnostics':diag,'by_type':rows,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'official_evaluation':'not_submitted; no API calls'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optim,indent=2)+'\n');print(json.dumps(diag),flush=True)
