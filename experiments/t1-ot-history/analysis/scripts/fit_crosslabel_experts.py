"""Conservative cross-label conditional kernel-transport experts on uncovered cells.
Keeps the scored neural output exactly on every previously covered shared type.
"""
from pathlib import Path
import ast,json,hashlib,platform,importlib.metadata
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist,pdist
from scipy.special import logsumexp
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from sklearn.neighbors import NearestNeighbors
import anndata as ad
import joblib
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/crosslabel_round17';OUT.mkdir(parents=True,exist_ok=True)
FLOW=ROOT/'analysis/results/architecture_round4';BEST=ROOT/'analysis/results/decoder_round6';SEED=20261123;NAME='neural_crosslabel_experts'
PLAN={'seed':SEED,'scope':'Exploratory new architecture: frozen best neural predictor plus gated cross-label kernel-transport experts. No API, external training data, or future labels.',
 'inspiration':[{'title':'TrajectoryNet (ICML2020)','url':'https://proceedings.mlr.press/v119/tong20a.html','relation':'Related distributional dynamics problem, not a reimplementation or imported model.'},{'title':'Mapping cells through time and space with moscot (Nature2025)','url':'https://www.nature.com/articles/s41586-024-08453-2','relation':'Motivates cross-stage state mapping; this implementation is custom NumPy/SciPy, not moscot.'}],
 'candidate':NAME,'architecture':'Cross-label compatible early pools -> entropy OT derived velocities -> independent RBF-kernel velocity expert for each newly covered late type -> uncertainty-gated short extrapolation -> existing constrained decoder.',
 'gate':'Only formerly unshared late types. Top early-type fraction among 30-nearest expression neighbors >=.90 in full early pool and >=.90 in EACH of two disjoint early halves, with the same winning early type. Each output cell must have >=.80 full-pool neighbors in that winning type.',
 'pool':'Early anchors drawn without replacement, weighted by appearances among the late group nearest30 compatible early neighbors; cap384. Late anchors cap384. Actual expression compatibility, NOT asserted ancestry.',
 'OT':'Uniform-marginal Sinkhorn inside each compatible pool, epsilon=.1 median squared distance, <=2000 iterations, marginal tolerance1e-6. Conditional early barycenter gives derived velocity.',
 'kernel':'RBF K based on median squared late-anchor distance; f(z)=mean_velocity+k(z,B)(K+.1I)^(-1)(v-mean_velocity). Objective squared error plus RKHS ridge penalty. 20% derived-label anchors for diagnostic; refit all anchors after diagnostic.',
 'extrapolation':'Fixed horizon .25 with4 Euler steps; speed cap derived-label velocity norm95%. Kernel support variance u=clip(1-k(K+.1I)^(-1)k.T,0,1); multiply each step velocity by1-u. Smaller update away from observed expert states.',
 'decoder':'Single original .1-regularized constrained decoder; source E9.5 expression anchor for newly covered cells, which were copied by old best. Shared-type outputs bitwise frozen.',
 'selection':'Thresholds/architecture fixed after descriptive neighbor audit; no independent validation claim, no parameter search based on future scores.',
 'limitations':['Expression neighbors are not proven ancestors; labels and PCA may be batch-sensitive.','The same-name diagnostic demonstrates nearest matching can fail for some types.','Kernel/OT held-out diagnostic labels are constructed from both training stages, not future truth.','Continuation of branch specification beyond E9.5 may be wrong.','Only two stages cannot establish acceleration or saturation.','Frozen source zero support misses newly activated genes.','Kernel variance is a support heuristic, not calibrated biological uncertainty.','The .25 horizon is a conservative design assumption, not a data-identified future interval.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
ns={'np':np,'minimize':minimize,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
for file,names in [('fit_decoder_t1.py',['evaluate']),('fit_gaussian_transport_t1.py',['optimize'])]:
 tree=ast.parse((ROOT/'analysis/scripts'/file).read_text())
 for name in names:
  node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[node],type_ignores=[]),file,'exec'),ns)
model=joblib.load(FLOW/'fitted_neural_flow.joblib');V=model['pca_components'];ns['V']=V;optimize=ns['optimize'];X=[];Z=[];labels=[]
for stage in ['E8.5','E9.5']:
 a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X.append(sp.csr_matrix(a.X));Z.append(np.asarray(X[-1]@V.T));labels.append(a.obs['celltype'].astype(str).to_numpy());del a
old=ad.read_h5ad(BEST/'neural_ot_decode_E10.5.h5ad');gen=np.load(FLOW/'generation_parameters.npz');src=gen['uniform_source_indices'];source=X[1][src].toarray();original=Z[1][src];outlabels=labels[1][src];shared=np.isin(outlabels,model['types']);assert np.array_equal(old.X[~shared],source[~shared])
neighbor=np.load(OUT/'neighbor_assignments.npz',allow_pickle=True);early_names=neighbor['early_type_names'];votes=neighbor['votes'];nidx=neighbor['neighbor_indices'];nreport=json.loads((OUT/'neighbor_audit.json').read_text());half_votes=[];rng=np.random.default_rng(SEED);partition=rng.permutation(len(Z[0]));halves=[partition[:len(partition)//2],partition[len(partition)//2:]]
for half in halves:
 nn=NearestNeighbors(n_neighbors=30,algorithm='brute').fit(Z[0][half]);_,ids=nn.kneighbors(Z[1]);labs=labels[0][half[ids]];half_votes.append(np.stack([(labs==c).mean(1) for c in early_names],axis=1))
np.savez_compressed(OUT/'gate_half_indices.npz',half0=halves[0],half1=halves[1]);gate=[];experts={};diagnostics=[];target=original.copy();selected=np.zeros(len(src),bool);confidence=np.zeros(len(src));all_halves=np.stack(half_votes)
# Preserve the actual original neural targets for the frozen shared branch.
target[shared]=gen['future_latent'][np.searchsorted(gen['union_source_indices'],src[shared])]
for ci,c in enumerate(sorted(set(labels[1])-set(labels[0]))):
 ix=np.flatnonzero(labels[1]==c);v=votes[ix].mean(0);winner=int(v.argmax());halfmean=np.array([hv[ix].mean(0) for hv in half_votes]);eligible=bool(v[winner]>=.9 and np.all(halfmean[:,winner]>=.9) and np.all(halfmean.argmax(1)==winner));record={'late_type':c,'early_pool_type':str(early_names[winner]),'full_vote':float(v[winner]),'half_votes':halfmean[:,winner].tolist(),'eligible':eligible,'n_late':len(ix)};gate.append(record)
 if not eligible:print('Gate rejected',c,record['full_vote'],record['half_votes'],flush=True);continue
 counts=np.bincount(nidx[ix].ravel(),minlength=len(Z[0])).astype(float);counts[labels[0]!=early_names[winner]]=0;pool=np.flatnonzero(counts);rr=np.random.default_rng(SEED+ci+100);i0=np.sort(rr.choice(pool,min(384,len(pool)),replace=False,p=counts[pool]/counts[pool].sum()));i1=np.sort(rr.choice(ix,min(384,len(ix)),replace=False));E=Z[0][i0];L=Z[1][i1]
 C=cdist(E,L,'sqeuclidean');eps=.1*np.median(C[C>0]);K=-C/eps;u=np.zeros(len(E));vlog=np.zeros(len(L));error=np.inf
 for it in range(2000):
  u=-np.log(len(E))-logsumexp(K+vlog[None,:],axis=1);vlog=-np.log(len(L))-logsumexp(K+u[:,None],axis=0)
  if it%25==0:
   P=np.exp(K+u[:,None]+vlog[None,:]);error=max(np.max(abs(P.sum(1)-1/len(E))),np.max(abs(P.sum(0)-1/len(L))))
   if error<1e-6:break
 assert error<1e-5;P=np.exp(K+u[:,None]+vlog[None,:]);ancestor=P.T@E/P.sum(0)[:,None];velocity=L-ancestor;cap=float(np.quantile(np.linalg.norm(velocity,axis=1),.95));bw=max(float(np.median(pdist(L,'sqeuclidean'))),1e-8)
 def kernel(a,b):return np.exp(-cdist(a,b,'sqeuclidean')/(2*bw))
 valid=rr.permutation(len(L))[:max(1,len(L)//5)];train=np.setdiff1d(np.arange(len(L)),valid);mu=velocity[train].mean(0);coef=cho_solve(cho_factor(kernel(L[train],L[train])+.1*np.eye(len(train))),velocity[train]-mu);vp=mu+kernel(L[valid],L[train])@coef;validation_mse=float(np.mean((vp-velocity[valid])**2));constant_mse=float(np.mean((mu-velocity[valid])**2))
 mu=velocity.mean(0);gram=kernel(L,L)+.1*np.eye(len(L));chol=cho_factor(gram);coef=cho_solve(chol,velocity-mu)
 output_rows=np.flatnonzero((outlabels==c)&(votes[src,winner]>=.8));pos=original[output_rows].copy();uncertainties=[]
 for step in range(4):
  kval=kernel(pos,L);unc=np.clip(1-np.sum(kval*cho_solve(chol,kval.T).T,axis=1),0,1);vel=mu+kval@coef;norm=np.linalg.norm(vel,axis=1);vel*=np.minimum(1,cap/np.maximum(norm,1e-12))[:,None];pos+=.25/4*(1-unc[:,None])*vel;uncertainties.append(unc)
 target[output_rows]=pos;selected[output_rows]=True;confidence[output_rows]=1-np.mean(uncertainties,axis=0)
 experts[c]={'early_pool_type':str(early_names[winner]),'early_indices':i0,'late_indices':i1,'ancestor':ancestor,'velocity':velocity,'anchors':L,'mean_velocity':mu,'kernel_coefficients':coef,'kernel_bandwidth_squared':bw,'ridge':.1,'cap':cap,'gram':gram}
 record['selected_output_cells']=len(output_rows);diagnostics.append({'late_type':c,'early_pool_type':str(early_names[winner]),'early_pool_size':len(pool),'n_early_anchors':len(E),'n_late_anchors':len(L),'ot_error':float(error),'derived_velocity_mse':validation_mse,'constant_velocity_mse':constant_mse,'mse_ratio':validation_mse/constant_mse,'mean_motion':float(np.linalg.norm(pos-original[output_rows],axis=1).mean()),'mean_kernel_support':float(confidence[output_rows].mean()),'selected_output_cells':len(output_rows)})
 print('Fitted',c,'output',len(output_rows),'diagnostic MSE ratio',round(validation_mse/constant_mse,3),flush=True)
assert not np.any(selected&shared);values=old.X.copy();unique,first,inverse=np.unique(src,return_index=True,return_inverse=True);optimization=[]
for j,r in enumerate(first):
 if not selected[r]:continue
 same=np.flatnonzero(inverse==j);assert np.all(selected[same]) and np.allclose(target[same],target[r],atol=1e-12,rtol=0)
 out,conv,accepted,niter=optimize(source[r],target[r]);values[same]=out;optimization.append({'source_index':int(src[r]),'converged':conv,'accepted':accepted,'iterations':niter})
assert np.array_equal(values[~selected],old.X[~selected]) and np.array_equal(values>0,old.X>0);assert np.isfinite(values).all() and values.min()>=0 and np.allclose(np.expm1(values.astype(float)).sum(1),10000,rtol=1e-6)
# Zero-motion decoder identity on selected source anchors.
identity_max=0.
for r in first[selected[first]][:20]:
 control,_,_,_=optimize(source[r],original[r]);identity_max=max(identity_max,float(np.max(abs(control-source[r]))))
assert identity_max==0
coords=values@V.T;bytype=[]
for d in diagnostics:
 c=d['late_type'];ix=(outlabels==c)&selected;mu_src=source[ix].mean(0,dtype=float);mu_pred=values[ix].mean(0,dtype=float);bytype.append({'late_type':c,'n':int(ix.sum()),'gene_mean_change_rmse':float(np.sqrt(np.mean((mu_pred-mu_src)**2))),'target_mean_displacement':float(np.linalg.norm((target[ix]-original[ix]).mean(0))),'actual_mean_displacement':float(np.linalg.norm((coords[ix]-original[ix]).mean(0))),'mean_decoder_residual':float(np.linalg.norm(coords[ix]-target[ix],axis=1).mean()),'decoded_variance_ratio':float(np.var(coords[ix],axis=0).sum()/np.var(original[ix],axis=0).sum())})
dest=OUT/f'{NAME}_E10.5.h5ad';output=ad.AnnData(X=values,obs=old.obs.copy(),var=old.var.copy());output.write_h5ad(dest,compression='gzip',compression_opts=1);check=ad.read_h5ad(dest);assert np.array_equal(check.X,values) and check.var_names.equals(old.var_names) and not len(check.obs.columns)
joblib.dump(experts,OUT/'crosslabel_kernel_experts.joblib');np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,future_latent=target,selected=selected,confidence=confidence,shared=shared)
(OUT/'gate_audit.json').write_text(json.dumps(gate,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optimization,indent=2)+'\n')
inputs=[FLOW/'fitted_neural_flow.joblib',FLOW/'generation_parameters.npz',BEST/'neural_ot_decode_E10.5.h5ad',OUT/'neighbor_assignments.npz',ROOT/'analysis/scripts/fit_decoder_t1.py',ROOT/'analysis/scripts/fit_gaussian_transport_t1.py']+[ROOT/f'data/raw/T1/{s}_RNA.h5ad' for s in ['E8.5','E9.5']]
manifest={**PLAN,'models':{NAME:{'architecture':PLAN['architecture']}},'files':{NAME:{'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}},'expert_diagnostics':diagnostics,'by_type':bytype,
 'diagnostics':{'previously_active_output_cells':int(shared.sum()),'newly_active_output_cells':int(selected.sum()),'remaining_copied_cells':int((~shared&~selected).sum()),'shared_best_output_bitwise_unchanged':True,'zero_support_unchanged':True,'mean_abs_change_vs_best':float(np.abs(values-old.X).mean()),'zero_motion_identity_max_difference':identity_max,'optimized_unique_cells':len(optimization),'converged':sum(x['converged'] for x in optimization),'accepted':sum(x['accepted'] for x in optimization)},
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','anndata','joblib']},'official_evaluation':'not_submitted; no API requests'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest['diagnostics']),flush=True)
