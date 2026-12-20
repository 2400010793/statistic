"""Freeze one shared-type gene-axis candidate on the guarded MMD backbone."""
from pathlib import Path
import json,hashlib
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
from shared_gene_axis_core import fit_shared_axis
from residual_axis_core import decode,extend_target

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/shared_gene_axis_round34';PREV=ROOT/'analysis/results/guarded_distribution_round33';FLOW=ROOT/'analysis/results/architecture_round4';NAME='guarded_gene_axis_mmd'
v=json.loads((OUT/'validation_results.json').read_text());assert v['axis_checks']['guarded_gene_axis']['passed']
for mode in ['null','sensitivity']:assert json.loads((OUT/f'{mode}_results.json').read_text())['passed']
ab=json.loads((ROOT/'analysis/results/shared_gene_axis_ablation34/validation_results.json').read_text())['summary']['axis_zero_shift'];real=v['summary']['guarded_gene_axis']
assert real['de500_shift_rmse']<ab['de500_shift_rmse'] and real['mmd2_eval_pca30']<ab['mmd2_eval_pca30'],'Learned shift must beat zero-shift mechanism control.'
PLAN={'scope':'Second local candidate, with a substantively different full-gene mean component; no official API.',
      'architecture':'Frozen noise-guarded MMD20D targets plus a type-specific empirical-Bayes and complementary-half-reliability-shrunk residual gene direction orthogonal to PCA; joint21D constrained decoding.',
      'fixed':['Same2000 source indices and original composition','Original1044 shared-type outputs;956 nonshared outputs frozen','Same legacy neural expression anchors','Original20D guarded-map forecast exactly preserved as a target','Added gene coordinate source@axis+.5*length','Same normalization, positive support, gain bounds and decoder regularization'],
      'limits':['No E10.5 truth or embryo-level validation','Repeated cell splits are exploratory','Added axis transfers historical mean change into the future; direction may turn','Same support excludes activation of previously zero genes','Noise and sensitivity checks do not establish official-score gains']}
(OUT/'candidate_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
model=joblib.load(FLOW/'fitted_neural_flow.joblib');V=model['pca_components'];par=np.load(PREV/'forecast_parameters.npz');src=par['source_indices'];selected=par['selected'];target=par['noise_guarded_target'];X=[];labels=[]
for stage in ['E8.5','E9.5']:
    a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X.append(sp.csr_matrix(a.X));labels.append(a.obs['celltype'].astype(str).to_numpy())
source=X[1][src].toarray();base=ad.read_h5ad(PREV/'noise_guarded_mmd_E10.5.h5ad');best=ad.read_h5ad(ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad');legacy=ad.read_h5ad(FLOW/'neural_ot_E10.5.h5ad');values=base.X.copy();fits={};rows=[];optim=[];replay=0.
unique,first,inverse=np.unique(src,return_index=True,return_inverse=True)
for k,c in enumerate(model['types']):
    ei=np.flatnonzero(labels[0]==c);li=np.flatnonzero(labels[1]==c);fit=fit_shared_axis(X[0][ei],X[1][li],V,seed=2026111801+k);fit['early_indices']=ei;fit['late_indices']=li;fits[c]=fit
    ix=np.flatnonzero(labels[1][src]==c);basis,goals=extend_target(source[ix],target[ix],V,fit,horizon=.5);lookup={r:goals[j] for j,r in enumerate(ix)}
    for j,r in enumerate(first):
        if r not in lookup:continue
        control=decode(legacy.X[r],target[r],V)[0];replay=max(replay,float(np.max(abs(control-base.X[r]))))
        pred,conv,accepted,niter=decode(legacy.X[r],lookup[r],basis);values[inverse==j]=pred;optim.append({'source_index':int(src[r]),'type':c,'converged':conv,'accepted':accepted,'iterations':niter})
    oldchange=base.X[ix].astype(float)-source[ix];newchange=values[ix].astype(float)-source[ix]
    rows.append({'celltype':c,'n_output':len(ix),'axis_length':fit['length'],'prior_variance':fit['prior_variance'],'mean_reliability':float(fit['reliability'].mean()),'max_PCA_overlap':float(np.max(abs(V@fit['axis']))),
                 'relative_difference_vs_guarded_motion':float(np.linalg.norm(values[ix].astype(float)-base.X[ix])/np.linalg.norm(oldchange)),
                 'mean_shift_norm_before':float(np.linalg.norm(oldchange.mean(0))),'mean_shift_norm_after':float(np.linalg.norm(newchange.mean(0)))})
    print(json.dumps(rows[-1]),flush=True)
assert replay==0 and all(r['converged'] and r['accepted'] for r in optim)
assert np.array_equal(values[~selected],best.X[~selected]) and np.array_equal(values>0,base.X>0)
assert values.dtype==np.float32 and np.isfinite(values).all() and values.min()>=0
norms=np.expm1(values.astype(float)).sum(1);assert np.allclose(norms,10000,rtol=1e-6)
dest=OUT/f'{NAME}_E10.5.h5ad';result=ad.AnnData(X=values,obs=base.obs.copy(),var=base.var.copy());result.write_h5ad(dest,compression='gzip',compression_opts=1);check=ad.read_h5ad(dest)
panel=json.loads((ROOT/'panels/index.json').read_text())['T1:val'];assert np.array_equal(check.X,values) and check.var_names.tolist()==(ROOT/'panels'/panel['genes_file']).read_text().splitlines() and panel['min_cells']<=check.n_obs<=panel['max_cells'] and len(check.obs.columns)==0
joblib.dump(fits,OUT/'candidate_axis_fits.joblib',compress=3);np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,selected=selected,future_latent=target)
inputs=[PREV/'run_manifest.json',PREV/'forecast_parameters.npz',PREV/'noise_guarded_mmd_E10.5.h5ad',FLOW/'fitted_neural_flow.joblib',FLOW/'neural_ot_E10.5.h5ad']+[ROOT/'analysis/scripts'/f for f in ['shared_gene_axis_core.py','consensus_residual_axis_core.py','residual_axis_core.py']]+[ROOT/f'data/raw/T1/{s}_RNA.h5ad' for s in ['E8.5','E9.5']]
diag={'shape':list(values.shape),'baseline_replay_max_error':replay,'n_unique_optimized':len(optim),'converged':sum(r['converged'] for r in optim),'accepted':sum(r['accepted'] for r in optim),'changed_rows_vs_best':int(np.any(values!=best.X,axis=1).sum()),'frozen_nonshared_rows':int((~selected).sum()),'row_sum_range':[float(norms.min()),float(norms.max())],
      'relative_full_gene_difference_vs_guarded_motion':float(np.linalg.norm(values.astype(float)-base.X)/np.linalg.norm(base.X.astype(float)-source))}
manifest={**PLAN,'models':{NAME:{'architecture':PLAN['architecture']}},'files':{NAME:{'path':str(dest),'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}},'diagnostics':diag,'by_type':rows,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'official_evaluation':'not_submitted; no API calls'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optim,indent=2)+'\n');print(json.dumps(diag),flush=True)
