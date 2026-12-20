"""Freeze one moving, self-debiased OT candidate; no official API activity."""
from pathlib import Path
import ast,hashlib,json
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
import joblib
import anndata as ad
from joint_family_core import weighted_transport
from transport_refinement_core import moving_forecast,head_from_velocity

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/moving_shared_round29';FLOW=ROOT/'analysis/results/architecture_round4';NAME='moving_ot_debiased'
validation=json.loads((OUT/'validation_results.json').read_text());assert validation['comparisons']['moving_debiased']['passed'], 'Do not generate proposed candidate if the prespecified positive check failed.'
PLAN={'name':NAME,'scope':'Single local candidate replacing shared-type dynamics in official best neural_ot_decode. No API calls.',
      'architecture':'Moving RBF velocity field, same-epsilon self-debiased OT displacement; reference anchors move along constant observed paths. Same original OT cross anchors and barycenters. RBF ridge.1 and median late squared-distance bandwidth.',
      'fixed':['2000 source cell indices and composition','original best1044 shared outputs selected','original neural donor identities and pre-corrected expression anchors','original type speed caps','future horizon.5 and8Euler steps','PCA20 and original constrained decoder','956 nonshared outputs exactly unchanged from official best'],
      'limits':['No future timepoint validates constant-velocity continuation.','Original neural anchor retained to isolate dynamics; it still carries old model information.','Positive support frozen, no new-gene activation.','No comparison score prediction or statistical significance claim.'],
      'selection':'One prespecified debiased arm. Raw moving field used only as an ablation; no type exclusions or horizon tuning.'}
(OUT/'candidate_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
ns={'np':np,'minimize':minimize,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
for filename,names in [('fit_decoder_t1.py',['evaluate']),('fit_gaussian_transport_t1.py',['optimize'])]:
    tree=ast.parse((ROOT/'analysis/scripts'/filename).read_text())
    for name in names:
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),filename,'exec'),ns)
optimize=ns['optimize'];model=joblib.load(FLOW/'fitted_neural_flow.joblib');V=model['pca_components'];ns['V']=V
X=[];Z=[];labels=[]
for stage in ['E8.5','E9.5']:
    a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X.append(sp.csr_matrix(a.X));Z.append(np.asarray(X[-1]@V.T));labels.append(a.obs['celltype'].astype(str).to_numpy())
gen=np.load(FLOW/'generation_parameters.npz');src=gen['uniform_source_indices'];lookup=np.searchsorted(gen['union_source_indices'],src);oldtarget=gen['future_latent'][lookup];target=oldtarget.copy();outlabels=labels[1][src];selected=np.isin(outlabels,model['types']);source=X[1][src].toarray()
legacy=ad.read_h5ad(FLOW/'neural_ot_E10.5.h5ad');best=ad.read_h5ad(ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad');anchor=legacy.X;values=best.X.copy();fits={};rows=[];optim=[];replay=0.
unique,first,inverse=np.unique(src,return_index=True,return_inverse=True)
for c in model['types']:
    pair=model['pairs'][c];E=Z[0][pair['early_indices']];L=Z[1][pair['late_indices']];cost=cdist(E,L,'sqeuclidean');eps=.1*np.median(cost[cost>0]);b=np.full(len(L),1/len(L));_,self_ancestor,error=weighted_transport(L,L,b,b,eps);vel=self_ancestor-pair['ancestor'];e=head_from_velocity(L,vel,model['caps'][c]);fits[c]={'head':e,'early_indices':pair['early_indices'],'late_indices':pair['late_indices'],'self_ancestor':self_ancestor,'cross_ancestor':pair['ancestor'],'epsilon':eps,'self_ot_error':error}
    meanerr=float(np.linalg.norm(vel.mean(0)-pair['velocity'].mean(0)));assert meanerr<1e-3
    ix=np.flatnonzero(outlabels==c);target[ix],support=moving_forecast(Z[1][src[ix]],e,horizon=.5,steps=8)
    for j,r in enumerate(first):
        if outlabels[r]!=c:continue
        control=optimize(anchor[r],oldtarget[r])[0];replay=max(replay,float(np.max(abs(control-best.X[r]))))
        pred,conv,accepted,niter=optimize(anchor[r],target[r]);values[inverse==j]=pred;optim.append({'source_index':int(src[r]),'type':c,'converged':conv,'accepted':accepted,'iterations':niter})
    oldmean=best.X[ix].mean(0,dtype=float);newmean=values[ix].mean(0,dtype=float);sourcemean=source[ix].mean(0,dtype=float);origz=Z[1][src[ix]];oldz=best.X[ix]@V.T;newz=values[ix]@V.T
    rows.append({'celltype':c,'n_output':len(ix),'mean_velocity_preservation_error':meanerr,'mean_support':float(support.mean()),'old_decoded_variance_ratio':float(np.var(oldz,axis=0).sum()/np.var(origz,axis=0).sum()),'new_decoded_variance_ratio':float(np.var(newz,axis=0).sum()/np.var(origz,axis=0).sum()),'mean_cell_gene_change_vs_best':float(np.linalg.norm(values[ix].astype(float)-best.X[ix],axis=1).mean()),'gene_mean_change_over_best_shift':float(np.linalg.norm(newmean-oldmean)/max(np.linalg.norm(oldmean-sourcemean),1e-12)),'target_change_over_best_motion':float(np.linalg.norm(target[ix]-oldtarget[ix],axis=1).mean()/np.linalg.norm(oldtarget[ix]-origz,axis=1).mean())})
    print(json.dumps(rows[-1]),flush=True)
assert replay==0.;assert np.array_equal(values[~selected],best.X[~selected]);assert np.array_equal(values>0,best.X>0);assert values.dtype==np.float32 and np.isfinite(values).all() and values.min()>=0
norms=np.expm1(values.astype(float)).sum(1);assert np.allclose(norms,10000,rtol=1e-6)
dest=OUT/f'{NAME}_E10.5.h5ad';result=ad.AnnData(X=values,obs=best.obs.copy(),var=best.var.copy());result.write_h5ad(dest,compression='gzip',compression_opts=1);check=ad.read_h5ad(dest)
assert np.array_equal(check.X,values) and check.var_names.equals(best.var_names) and len(check.obs.columns)==0
panel=json.loads((ROOT/'panels/index.json').read_text())['T1:val'];assert check.var_names.tolist()==(ROOT/'panels'/panel['genes_file']).read_text().splitlines();assert panel['min_cells']<=check.n_obs<=panel['max_cells']
joblib.dump(fits,OUT/'candidate_fits.joblib',compress=3);np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,selected=selected,future_latent=target,original_target=oldtarget)
inputs=[FLOW/'fitted_neural_flow.joblib',FLOW/'generation_parameters.npz',FLOW/'neural_ot_E10.5.h5ad',ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad']+[ROOT/'analysis/scripts'/f for f in ['transport_refinement_core.py','joint_family_core.py','fit_decoder_t1.py','fit_gaussian_transport_t1.py']]+[ROOT/f'data/raw/T1/{s}_RNA.h5ad' for s in ['E8.5','E9.5']]
manifest={**PLAN,'models':{NAME:{'architecture':PLAN['architecture']}},'files':{NAME:{'path':str(dest),'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}},'by_type':rows,'diagnostics':{'baseline_replay_max_error':replay,'n_unique_optimized':len(optim),'converged':sum(r['converged'] for r in optim),'accepted':sum(r['accepted'] for r in optim),'changed_output_rows':int(np.any(values!=best.X,axis=1).sum()),'frozen_nonshared_rows':int((~selected).sum()),'inverse_log_row_sum_range':[float(norms.min()),float(norms.max())],'global_mean_change_over_best_shift':float(np.linalg.norm(values.mean(0,dtype=float)-best.X.mean(0,dtype=float))/np.linalg.norm(best.X.mean(0,dtype=float)-source.mean(0,dtype=float)))},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'official_evaluation':'not_submitted; no API requests'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optim,indent=2)+'\n');print(json.dumps(manifest['diagnostics']),flush=True)
