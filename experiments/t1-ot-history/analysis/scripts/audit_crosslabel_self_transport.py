"""Same-distribution negative control and one self-transport correction candidate."""
from pathlib import Path
import ast,json,hashlib,platform,importlib.metadata
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
import anndata as ad
import joblib
from crosslabel_core import barycenter,forecast,cosine
ROOT=Path(__file__).resolve().parents[2];PREV=ROOT/'analysis/results/crosslabel_round17';OUT=ROOT/'analysis/results/crosslabel_audit_round18';OUT.mkdir(parents=True,exist_ok=True)
NAME='neural_crosslabel_debiased';SEED=20261125
PLAN={'seed':SEED,'scope':'Mechanism negative-control audit and self-transport-corrected prototype; no API or future truth.',
 'question':'Does entropy OT assign nonzero local velocity even if early and late clouds are identical?',
 'correction':'For each late anchor b, raw velocity=b-cross_ancestor. Self-correction velocity=self_ancestor-cross_ancestor, with self transport L->L at the SAME epsilon as the cross-stage map.',
 'fixed':['all original cross-label compatible pools and anchors','PCA20','kernel bandwidth, ridge and support gate','original raw speed cap','horizon .25 and4steps','selected362 outputs and source sample','source anchors, constrained decoder and all other outputs'],
 'negative_control':'Use the exact same late cloud on both sides. Original labels are b-self_ancestor; corrected labels are identically zero. This is a mechanistic identity test, not future validation.',
 'limits':['Self-debiasing cannot identify real ancestry or extrapolation persistence.','Exact same-cloud identity is an algebraic property, not a measured forecast win.','A smaller movement after correction is not automatically more accurate.','Original candidate preserved; no coefficient search.'],
 'source':{'title':'Feydy et al., AISTATS2019, Interpolating between Optimal Transport and MMD using Sinkhorn Divergences','url':'https://proceedings.mlr.press/v89/feydy19a.html','relation':'Self-cost debiasing motivation. Our application is a custom self-barycenter velocity correction, not a claim of reproducing the paper training algorithm.'}}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
ns={'np':np,'minimize':minimize,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
for file,names in [('fit_decoder_t1.py',['evaluate']),('fit_gaussian_transport_t1.py',['optimize'])]:
 tree=ast.parse((ROOT/'analysis/scripts'/file).read_text())
 for name in names:
  node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[node],type_ignores=[]),file,'exec'),ns)
flow=joblib.load(ROOT/'analysis/results/architecture_round4/fitted_neural_flow.joblib');V=flow['pca_components'];ns['V']=V;optimize=ns['optimize'];experts=joblib.load(PREV/'crosslabel_kernel_experts.joblib');par=np.load(PREV/'forecast_parameters.npz');src=par['source_indices'];selected=par['selected'];target=par['future_latent'].copy();Z=[]
for stage in ['E8.5','E9.5']:
 a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X=sp.csr_matrix(a.X);Z.append(np.asarray(X@V.T))
 if stage=='E9.5':source=X[src].toarray();labels=a.obs['celltype'].astype(str).to_numpy();outlabels=labels[src]
 del a,X
base=ad.read_h5ad(ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad');raw=ad.read_h5ad(PREV/'neural_crosslabel_experts_E10.5.h5ad');original=Z[1][src];rows=[];corrected_experts={};replay_max=0.
for c,e in experts.items():
 E=Z[0][e['early_indices']];L=e['anchors'];C=cdist(E,L,'sqeuclidean');epsilon=.1*np.median(C[C>0]);self_anc,selferr=barycenter(L,L,epsilon);bias=L-self_anc;cv=e['velocity']-bias;chol=cho_factor(e['gram']);cm=cv.mean(0);coef=cho_solve(chol,cv-cm);ix=np.flatnonzero(selected&(outlabels==c))
 replay,_=forecast(original[ix],L,e['gram'],e['kernel_bandwidth_squared'],e['cap'],e['mean_velocity'],e['kernel_coefficients']);replay_max=max(replay_max,float(np.max(abs(replay-par['future_latent'][ix]))));assert replay_max<1e-10
 corrected,support=forecast(original[ix],L,e['gram'],e['kernel_bandwidth_squared'],e['cap'],cm,coef);target[ix]=corrected
 nullcoef=cho_solve(chol,bias-bias.mean(0));null,_=forecast(original[ix],L,e['gram'],e['kernel_bandwidth_squared'],e['cap'],bias.mean(0),nullcoef);zero,_=forecast(original[ix],L,e['gram'],e['kernel_bandwidth_squared'],e['cap'],np.zeros(20),np.zeros_like(coef));assert np.array_equal(zero,original[ix])
 row={'late_type':c,'n_output':len(ix),'self_regularization_velocity_rms':float(np.sqrt(np.mean(np.sum(bias*bias,axis=1)))),'raw_velocity_rms':float(np.sqrt(np.mean(np.sum(e['velocity']**2,axis=1)))),'corrected_velocity_rms':float(np.sqrt(np.mean(np.sum(cv*cv,axis=1)))),
 'self_bias_mean_norm':float(np.linalg.norm(bias.mean(0))),'mean_velocity_preservation_error':float(np.linalg.norm(cm-e['mean_velocity'])),
 'raw_forecast_motion':float(np.linalg.norm(replay-original[ix],axis=1).mean()),'corrected_forecast_motion':float(np.linalg.norm(corrected-original[ix],axis=1).mean()),
 'same_cloud_raw_motion':float(np.linalg.norm(null-original[ix],axis=1).mean()),'same_cloud_corrected_motion':float(np.linalg.norm(zero-original[ix],axis=1).mean()),
 'same_cloud_raw_variance_ratio':float(np.var(null,axis=0).sum()/np.var(original[ix],axis=0).sum()),
 'crossstage_target_variance_raw':float(np.var(replay,axis=0).sum()/np.var(original[ix],axis=0).sum()),'crossstage_target_variance_corrected':float(np.var(corrected,axis=0).sum()/np.var(original[ix],axis=0).sum()),
 'mean_motion_direction_cosine':float(cosine((replay-original[ix]).mean(0),(corrected-original[ix]).mean(0))),'self_ot_marginal_error':selferr}
 assert row['mean_velocity_preservation_error']<1e-3
 rows.append(row);corrected_experts[c]={**e,'self_ancestor':self_anc,'cross_epsilon':epsilon,'corrected_velocity':cv,'corrected_mean':cm,'corrected_coefficients':coef};print(c,json.dumps(row),flush=True)
values=base.X.copy();unique,first,inverse=np.unique(src,return_index=True,return_inverse=True);optim=[];rawcontrol=0.
for j,r in enumerate(first):
 if not selected[r]:continue
 control,_,_,_=optimize(source[r],par['future_latent'][r]);rawcontrol=max(rawcontrol,float(np.max(abs(control-raw.X[r]))));out,conv,accepted,niter=optimize(source[r],target[r]);values[inverse==j]=out;optim.append({'source':int(src[r]),'converged':conv,'accepted':accepted,'iterations':niter})
assert rawcontrol==0 and np.array_equal(values[~selected],base.X[~selected]);assert np.array_equal(values>0,base.X>0) and np.isfinite(values).all() and values.min()>=0;assert np.allclose(np.expm1(values.astype(float)).sum(1),10000,rtol=1e-6)
coords=values@V.T
for r in rows:
 ix=selected&(outlabels==r['late_type']);r['decoded_variance_ratio']=float(np.var(coords[ix],axis=0).sum()/np.var(original[ix],axis=0).sum());r['decoder_target_residual']=float(np.linalg.norm(coords[ix]-target[ix],axis=1).mean());r['gene_mean_change_vs_raw_rmse']=float(np.sqrt(np.mean((values[ix].mean(0,dtype=float)-raw.X[ix].mean(0,dtype=float))**2)))
dest=OUT/f'{NAME}_E10.5.h5ad';a=ad.AnnData(X=values,obs=base.obs.copy(),var=base.var.copy());a.write_h5ad(dest,compression='gzip',compression_opts=1);check=ad.read_h5ad(dest);assert np.array_equal(check.X,values) and check.var_names.equals(base.var_names)
joblib.dump(corrected_experts,OUT/'corrected_experts.joblib');np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,selected=selected,future_latent=target)
inputs=[PREV/'crosslabel_kernel_experts.joblib',PREV/'forecast_parameters.npz',PREV/'neural_crosslabel_experts_E10.5.h5ad',ROOT/'analysis/scripts/crosslabel_core.py',ROOT/'analysis/scripts/fit_decoder_t1.py',ROOT/'analysis/scripts/fit_gaussian_transport_t1.py']
manifest={**PLAN,'models':{NAME:{'architecture':'Frozen best shared branch plus same-epsilon self-barycenter-corrected cross-label RBF experts for362 uncovered outputs'}},'files':{NAME:{'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}},'diagnostics':{'raw_target_replay_max_error':replay_max,'raw_output_replay_max_error':rawcontrol,'newly_covered_cells':int(selected.sum()),'unselected_outputs_unchanged':True,'n_unique_optimized':len(optim),'converged':sum(x['converged'] for x in optim)},'by_type':rows,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'official_evaluation':'not_submitted; no API requests'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optim,indent=2)+'\n')
