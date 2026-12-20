"""Single-factor centered neural-motion shrinkage with frozen anchors/decoder.
The half-residual arm is fixed before running; endpoint arms are controls.
"""
from pathlib import Path
import ast,hashlib,json,platform,importlib.metadata
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
import anndata as ad
import joblib
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/neural_shrink_round15';OUT.mkdir(parents=True,exist_ok=True)
FLOW=ROOT/'analysis/results/architecture_round4';BEST=ROOT/'analysis/results/decoder_round6';SEED=20261121
PLAN={'round':15,'seed':SEED,'scope':'Offline mechanism experiment, no API or held-out future truth.',
 'arms':{'original_control':1.0,'neural_residual_half':0.5,'mean_motion_boundary':0.0},
 'candidate':'neural_residual_half','selection':'Exactly one prespecified moderate candidate lambda=.5. Lambda=1 is a reproduction control, lambda=0 is a diagnostic boundary. No tuning or claim of future improvement.',
 'formula':'d_i=z_future_i-z_source_i; within the fixed output batch and each shared type, d_bar=mean(d_i); target_lambda=z_source_i+d_bar+lambda*(d_i-d_bar). Lambda=1 uses saved targets verbatim.',
 'fixed':['network and PCA','2000 source indices/order and composition','donor identities and zero support','original neural pre-corrected expression anchor','decoder objective, gain bounds, regularization and optimizer','mean latent target within each shared type'],
 'decoder':'Single optimization from legacy neural anchor, never a second pass from the scored output; regularization .1, log gain bound log(2), L-BFGS maxiter100.',
 'checks':['lambda=1 reproduces scored best','target mean invariant','source duplicates map identically','unshared outputs unchanged','finite nonnegative log-normalized float32; official gene order','effect on actual decoded mean, variance, support departure and baseline differential-expression ranking'],
 'limitations':['Counterfactual target is not E10.5 ground truth.','Lower variance or staying near E9.5 is not an accuracy objective.','Latent target mean invariance does not guarantee gene-expression mean invariance after nonlinear decoding.','Legacy anchors already carry neural pre-correction, and zero support is frozen.','Shared-type rows are 1044/2000; remaining rows unchanged.','No clean future temporal holdout is available.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
ns={'np':np,'minimize':minimize,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
for file,names in [('fit_decoder_t1.py',['evaluate','summary','geometry']),('fit_gaussian_transport_t1.py',['optimize'])]:
 tree=ast.parse((ROOT/'analysis/scripts'/file).read_text())
 for name in names:
  node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[node],type_ignores=[]),file,'exec'),ns)
model=joblib.load(FLOW/'fitted_neural_flow.joblib');V=model['pca_components'];ns['V']=V;optimize=ns['optimize'];geometry=ns['geometry']
gen=np.load(FLOW/'generation_parameters.npz');src=gen['uniform_source_indices'];lookup=np.searchsorted(gen['union_source_indices'],src);future=gen['future_latent'][lookup];donor=gen['donor_indices'][lookup]
late=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad');S=sp.csr_matrix(late.X);labels=late.obs['celltype'].astype(str).to_numpy();source=S[src].toarray();Z=np.asarray(S@V.T);original=Z[src];outlabels=labels[src];shared=np.isin(outlabels,model['types'])
legacy=ad.read_h5ad(FLOW/'neural_ot_E10.5.h5ad');best=ad.read_h5ad(BEST/'neural_ot_decode_E10.5.h5ad');anchor=legacy.X;B=best.X;assert legacy.var_names.equals(late.var_names) and best.var_names.equals(late.var_names)
assert np.array_equal(anchor>0,B>0) and np.array_equal(anchor[~shared],source[~shared])
unique,first,inverse=np.unique(src,return_index=True,return_inverse=True)
displacement=future-original;mean_motion=np.zeros_like(displacement)
for c in model['types']:
 ix=outlabels==c;mean_motion[ix]=displacement[ix].mean(0)
base_mean=B.mean(0,dtype=float);source_mean=source.mean(0,dtype=float);base_delta=base_mean-source_mean;top=np.argsort(np.abs(base_delta))[-500:];active=np.abs(base_delta)>1e-5
best_coords=B@V.T;rows=[];files={};models={};diagnostics={};optimization={};types={};means={}
# E9.5 leave-one-out support threshold is diagnostic only.
neighborhoods={}
for c in model['types']:
 idx=np.flatnonzero(labels==c);L=Z[idx];nn=NearestNeighbors(n_neighbors=min(11,len(L)),algorithm='brute').fit(L);ds,ids=nn.kneighbors(L)
 loo=np.array([dd[jj!=i][:min(10,len(L)-1)].mean() for i,(dd,jj) in enumerate(zip(ds,ids))]);neighborhoods[c]=(idx,nn,float(np.quantile(loo,.95)))
for name,lam in PLAN['arms'].items():
 target=future.copy() if lam==1 else original+mean_motion+lam*(displacement-mean_motion)
 assert np.array_equal(target[~shared],original[~shared]);max_mean_error=0.
 for c in model['types']:
  ix=outlabels==c;max_mean_error=max(max_mean_error,float(np.max(np.abs(target[ix].mean(0)-future[ix].mean(0)))))
 assert max_mean_error<1e-10
 values=anchor.copy();optim=[]
 for j,r in enumerate(first):
  if not shared[r]:continue
  matches=np.flatnonzero(inverse==j);assert np.allclose(target[matches],target[r],atol=1e-12,rtol=0)
  out,conv,accepted,niter=optimize(anchor[r],target[r]);values[matches]=out
  optim.append({'source_index':int(src[r]),'converged':conv,'accepted':accepted,'iterations':niter})
 assert np.isfinite(values).all() and values.min()>=0 and values.dtype==np.float32
 assert np.array_equal(values>0,anchor>0) and np.array_equal(values[~shared],B[~shared])
 sums=np.expm1(values.astype(float)).sum(1);assert np.allclose(sums,10000,rtol=1e-6)
 coords=values@V.T;geo,err,_=geometry(coords,original,target,shared);predmean=values.mean(0,dtype=float);delta=predmean-source_mean
 pertype=[]
 for c in model['types']:
  ix=outlabels==c;idx,nn,threshold=neighborhoods[c];ds,ids=nn.kneighbors(coords[ix]);exclude=np.searchsorted(idx,src[ix]);distance=np.array([dd[jj!=ex][:min(10,len(idx)-1)].mean() for dd,jj,ex in zip(ds,ids,exclude)])
  baseline_motion=(best_coords[ix]-original[ix]).mean(0);actual_change=(coords[ix]-best_coords[ix]).mean(0)
  source_cov=np.var(original[ix],axis=0).sum();old_mean=B[ix].mean(0,dtype=float);new_mean=values[ix].mean(0,dtype=float);source_type_mean=source[ix].mean(0,dtype=float)
  pertype.append({'celltype':c,'n':int(ix.sum()),'target_mean_max_difference':float(np.max(np.abs(target[ix].mean(0)-future[ix].mean(0)))),
   'target_variance_ratio':float(np.var(target[ix],axis=0).sum()/source_cov),'decoded_variance_ratio':float(np.var(coords[ix],axis=0).sum()/source_cov),
   'decoded_mean_change_vs_best_norm':float(np.linalg.norm(actual_change)),'decoded_mean_change_over_best_motion':float(np.linalg.norm(actual_change)/max(np.linalg.norm(baseline_motion),1e-12)),
   'gene_mean_rmse_vs_best':float(np.sqrt(np.mean((new_mean-old_mean)**2))),
   'gene_mean_change_over_best_shift_norm':float(np.linalg.norm(new_mean-old_mean)/max(np.linalg.norm(old_mean-source_type_mean),1e-12)),
   'decoded_outside_95_fraction':float(np.mean(distance>threshold)),'mean_target_residual':float(err[ix].mean())})
  means[f'{name}__{c}']=new_mean
 changes=values.astype(float)-B;diffcoords=coords-best_coords;total=np.sum(changes**2,axis=1);orthogonal=np.maximum(0,total-np.sum(diffcoords**2,axis=1))
 diag={'lambda':lam,'target_mean_max_error':max_mean_error,'geometry':geo,
  'max_control_difference_vs_best':float(np.max(np.abs(changes))) if lam==1 else None,
  'mean_absolute_expression_change_vs_best':float(np.abs(changes).mean()),'mean_shared_L2_change_vs_best':float(np.sqrt(total[shared]).mean()),
  'mean_shared_PCA_orthogonal_change_norm':float(np.sqrt(orthogonal[shared]).mean()),
  'global_gene_mean_rmse_vs_best':float(np.sqrt(np.mean((predmean-base_mean)**2))),
  'global_gene_mean_change_over_best_shift_norm':float(np.linalg.norm(predmean-base_mean)/np.linalg.norm(base_delta)),
  'de_shift_spearman_vs_best_active_genes':float(spearmanr(delta[active],base_delta[active]).statistic),
  'top500_best_change_sign_retention':float(np.mean(np.sign(delta[top])==np.sign(base_delta[top]))),
  'decoded_outside_95_fraction':float(np.average([x['decoded_outside_95_fraction'] for x in pertype],weights=[x['n'] for x in pertype])),
  'mean_decoded_variance_ratio_macro':float(np.mean([x['decoded_variance_ratio'] for x in pertype])),
  'all_positive_support_equal_best':True,'unshared_unchanged':True,'converged':sum(x['converged'] for x in optim),'accepted':sum(x['accepted'] for x in optim),'n_unique_shared':len(optim),'inverse_log_sum_min_max':[float(sums.min()),float(sums.max())]}
 if lam==1:assert diag['max_control_difference_vs_best']==0
 if name==PLAN['candidate']:
  dest=OUT/f'{name}_E10.5.h5ad';a=ad.AnnData(X=values,obs=best.obs.copy(),var=best.var.copy());a.write_h5ad(dest,compression='gzip',compression_opts=1)
  check=ad.read_h5ad(dest);assert np.array_equal(check.X,values) and check.var_names.equals(best.var_names) and not len(check.obs.columns)
  panel=json.loads((ROOT/'panels/index.json').read_text())['T1:val'];assert check.var_names.tolist()==(ROOT/'panels'/panel['genes_file']).read_text().splitlines();assert panel['min_cells']<=check.n_obs<=panel['max_cells']
  files[name]={'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size};models[name]={'architecture':'Frozen scored neural forecast; retain per-type output mean displacement and halve centered cell-specific displacement; frozen neural donor anchor and constrained decoder'}
  del check,a
 np.savez_compressed(OUT/f'{name}_targets.npz',source_indices=src,donor_indices=donor,original_target=future,future_latent=target,mean_motion=mean_motion,lambda_value=lam)
 diagnostics[name]=diag;types[name]=pertype;optimization[name]=optim
 print(name,json.dumps(diag),flush=True)
 del values,changes
np.savez_compressed(OUT/'per_type_gene_means.npz',**means)
inputs=[FLOW/'fitted_neural_flow.joblib',FLOW/'generation_parameters.npz',FLOW/'neural_ot_E10.5.h5ad',BEST/'neural_ot_decode_E10.5.h5ad',ROOT/'data/raw/T1/E9.5_RNA.h5ad',ROOT/'analysis/scripts/fit_decoder_t1.py',ROOT/'analysis/scripts/fit_gaussian_transport_t1.py']
manifest={**PLAN,'models':models,'files':files,'diagnostics':diagnostics,'by_type':types,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','anndata','joblib']},'official_evaluation':'not_submitted; no API requests'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optimization,indent=2)+'\n')
