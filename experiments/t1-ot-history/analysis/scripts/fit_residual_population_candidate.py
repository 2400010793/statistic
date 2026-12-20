"""Build one locally validated candidate; no API or submission."""
from pathlib import Path
import json,hashlib
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
from residual_population_core import fit_residual_direction
from protected_residual_decoder import protected_decode
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'analysis/results';OUT=R/'residual_population_round47';BASE=R/'population_direction_round40';NAME='neural_orthogonal_mean_debias'
read=lambda p:json.loads(p.read_text())
assert read(OUT/'review_summary.json')['passed']
PLAN={'architecture':'Start frozen scored-best neural_population_direction. Preserve its successful global historical coordinate. Estimate unwanted mean displacement in its49D orthogonal complement, shrink its norm by projected sampling-noise energy, correct half along one direction. Freeze48 remaining coordinates and the original global coordinate, preserve positive support and10000 normalization.',
'horizon':.5,'missing_fraction':.5,'source_sample':'Exactly same2000 output cells including duplicates,1883 unique sources; no seed selection.',
'limits':['Two timepoints do not verify future continuation.','Historical whole-population statistics mix composition, expression and batch.','Noise estimate is approximate, duplicate source rows are not independent; source-half sensitivity is reported.','Reused historical folds are exploratory, not independent future replicates.'],
'candidate_gate':'All historical, null and source-sensitivity gates passed. Future source-half correction cosine>=.8 and length ratio [.5,1.5]; coordinate error<1e-5; accepted optimizations>=95%; finite nonnegative normalized matrix and panel order.',
'official_activity':'none; no upload, format_only or scored evaluation'}
(OUT/'candidate_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
best=ad.read_h5ad(BASE/'neural_population_direction_E10.5.h5ad');src=np.load(BASE/'forecast_parameters.npz')['source_indices'];old=joblib.load(BASE/'candidate_axis.joblib');guard=old['guard'];prior_axis=old['axis']
data=[ad.read_h5ad(ROOT/f'data/raw/T1/{s}_RNA.h5ad') for s in ['E8.5','E9.5']];X=[sp.csr_matrix(a.X) for a in data];labels=data[1].obs['celltype'].astype(str).to_numpy()[src]
ref=X[1][src].toarray();base=best.X;Z=[np.asarray(x@guard.T) for x in X];fit=fit_residual_direction(ref,base,guard,old['shrunken_history'],*Z,horizon=.5)
assert fit['length']>0
axis=fit['axis'];constraints=np.vstack([fit['guard'],prior_axis]);assert constraints.shape==(49,best.n_vars) and np.max(abs(constraints@axis))<1e-9
unique,first,inverse=np.unique(src,return_index=True,return_inverse=True);assert np.array_equal(base,base[first][inverse]);stability=[]
# Perturb unique source clusters, retaining the original multiplicity of each selected cluster.
for rep in range(3):
 selected=np.random.default_rng(2026113000+rep).choice(unique,len(unique)//2,replace=False);ix=np.flatnonzero(np.isin(src,selected))
 alt=fit_residual_direction(ref[ix],base[ix],guard,old['shrunken_history'],*Z,horizon=.5);cos=float(axis@alt['axis']);ratio=alt['length']/fit['length'];stability.append({'rep':rep,'rows':len(ix),'unique':len(selected),'cosine':cos,'length_ratio':ratio,'passed':cos>=.8 and .5<=ratio<=1.5})
assert all(r['passed'] for r in stability),stability
pred=base.copy();audit=[]
for n,(row,source_id) in enumerate(zip(first,unique)):
 value,d=protected_decode(base[row],constraints,axis,float(base[row].astype(float)@axis+.5*fit['length']));pred[inverse==n]=value;audit.append({'source_index':int(source_id),**d})
 if n%400==0:print(json.dumps({'completed_unique':n,'total':len(unique)}),flush=True)
error=float(np.max(abs((pred.astype(float)-base)@constraints.T)));norms=np.expm1(pred.astype(float)).sum(1)
assert error<1e-5 and np.array_equal(pred>0,base>0) and np.isfinite(pred).all() and np.allclose(norms,10000,rtol=1e-6)
assert sum(d['accepted'] for d in audit)>=.95*len(audit)
panel=read(ROOT/'panels/index.json')['T1:val'];assert best.var_names.tolist()==(ROOT/'panels'/panel['genes_file']).read_text().splitlines();assert panel['min_cells']<=len(pred)<=panel['max_cells'] and len(best.obs.columns)==0
path=OUT/f'{NAME}_E10.5.h5ad';ad.AnnData(X=pred,obs=best.obs.copy(),var=best.var.copy()).write_h5ad(path,compression='gzip',compression_opts=1);check=ad.read_h5ad(path);assert np.array_equal(check.X,pred)
joblib.dump(fit,OUT/'candidate_residual_fit.joblib',compress=3);np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,baseline_axis=base.astype(float)@axis,candidate_axis=pred.astype(float)@axis)
mean_before=(base.astype(float)-ref).mean(0)@guard.T;mean_after=(pred.astype(float)-ref).mean(0)@guard.T
diagnostics={'shape':list(pred.shape),'unique_optimized':len(audit),'accepted':sum(d['accepted'] for d in audit),'converged':sum(d['converged'] for d in audit),'protected_dimensions':49,'max_preserved_coordinate_error':error,'original_global_axis_error':float(np.max(abs((pred.astype(float)-base)@prior_axis))),'history_projection_norm':float(np.linalg.norm(guard@old['shrunken_history'])),'raw_residual_length':fit['raw_length'],'shrunk_residual_length':fit['length'],'weight':fit['weight'],'noise_energy':fit['noise_energy'],'target_axis_shift':.5*fit['length'],'actual_axis_shift':float((pred.astype(float)-base).mean(0)@axis),'mean_drift_norm_before':float(np.linalg.norm(mean_before)),'mean_drift_norm_after':float(np.linalg.norm(mean_after)),'mean_cell_change_norm':float(np.linalg.norm(pred.astype(float)-base,axis=1).mean()),'changed_rows':int(np.any(pred!=base,axis=1).sum()),'row_sum_range':[float(norms.min()),float(norms.max())],'source_cluster_half_sensitivity':stability}
by_type=[{'type':c,'n_output':int((labels==c).sum()),'mean_cell_change_norm':float(np.linalg.norm(pred[labels==c].astype(float)-base[labels==c],axis=1).mean())} for c in sorted(set(labels))]
inputs=[BASE/'neural_population_direction_E10.5.h5ad',BASE/'candidate_axis.joblib',BASE/'forecast_parameters.npz',ROOT/'analysis/scripts/residual_population_core.py',ROOT/'analysis/scripts/protected_residual_decoder.py']+[ROOT/f'data/raw/T1/{s}_RNA.h5ad' for s in ['E8.5','E9.5']]
manifest={**PLAN,'models':{NAME:{'architecture':PLAN['architecture']}},'files':{NAME:{'path':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}},'diagnostics':diagnostics,'by_type':by_type,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'official_evaluation':'not_submitted; no API calls'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
(OUT/'candidate_readiness.json').write_text(json.dumps({'candidate':NAME,'recommended_for_one_exploratory_evaluation':True,'local_gates_passed':True,'local_format_checks_passed':True,'online_format_checked':False,'submitted':False,'auto_submit':False,'sha256':manifest['files'][NAME]['sha256'],'caveat':'Historical cell splits have been repeatedly reused. No guarantee of future score gain.'},indent=2)+'\n')
print(json.dumps(diagnostics),flush=True)
