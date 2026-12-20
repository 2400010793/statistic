"""Type-conditional Gaussian OT extrapolation with a frozen sparse decoder.

Offline only. All distributions are fitted from released E8.5 and E9.5 data.
"""
from pathlib import Path
import ast,hashlib,json,platform,importlib.metadata
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
import anndata as ad
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
FLOW=ROOT/'analysis/results/architecture_round4';BEST=ROOT/'analysis/results/decoder_round6'
OUT=ROOT/'analysis/results/gaussian_round10';OUT.mkdir(exist_ok=True,parents=True)
NAME='adaptive_gaussian_decode';SEED=20261116
PLAN={'seed':SEED,'round':10,'target':'E10.5','name':NAME,
 'models':{NAME:{'architecture':'Type-conditional Ledoit-Wolf Gaussian OT affine extrapolation; nested-selected covariance strength; mean-preserving batch deformation; frozen donor support and constrained decoder'}},
 'scope':'Offline candidate only. No submissions, format API calls, external data or E10.5 ground truth.',
 'fixed':['original 2000 source indices and order','cell composition','PCA20','original neural donor indices and expression anchor','zero support','decoder objective and optimization'],
 'covariance':'Separate Ledoit-Wolf covariance per type and observed stage; eigenvalue floor max(1e-8,1e-6*trace(cov)/20).',
 'transport':'A=S0^(-1/2) (S0^(1/2) S1 S0^(1/2))^(1/2) S0^(-1/2); maps early Gaussian to late Gaussian.',
 'forecast':'A_beta=I+beta*(A-I); z_future=sample_mean+0.5*(mu1-mu0)+B*(z_late-sample_mean), B=I+h_cov*(I-A_beta^(-1)); h_cov=0.5*n_min/(n_min+100). Clamp eigenvalues of B to [0.5,1.5].',
 'mean_horizon':.5,'covariance_horizon':'0.5*n_min/(n_min+100)','deformation_eigenvalue_bounds':[.5,1.5],
 'selection':'Type-specific shape strength beta chosen from [0,.25,.5,.75,1] on five inner observed-stage cell-half splits. Nested outer splits evaluate the selection rule. No official-score tuning.',
 'decoder':'Identical .1 expression trust penalty and smooth pre-normalization count gains [0.5,2] as scored decoder; unchanged raw neural expression anchor, not repeated refinement.',
 'local_validation':'Five outer observed-stage cell-half splits. Select beta using three inner splits of outer fitting cells only; then fit moments on outer fitting cells and evaluate on untouched outer checking cells. Center deformation on the available early checking batch mean, without using late checking cells. Full-data beta uses five inner splits. PCA is fixed from all released training stages, so this is conditional-on-representation moment generalization, NOT fully independent end-to-end or future validation.',
 'limitations':['Gaussian approximation ignores branches within a type.', 'Covariance shrinkage and bounded extrapolation trade bias for stability.',
 'Historical covariance changes need not continue.', 'Inherited donor choices and support were chosen using the old neural forecast; this isolates target changes but may constrain the Gaussian model.',
 'PCA20 does not capture all transcriptomic variation.', 'Unmatched types remain unchanged.', 'Cell halves cannot assess embryo or batch variation.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
# Import pure functions only, without executing the old fitting script.
tree=ast.parse((ROOT/'analysis/scripts/fit_decoder_t1.py').read_text())
ns={'np':np,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
for name in ['evaluate','summary','geometry']:
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'saved_decoder_function','exec'),ns)
evaluate=ns['evaluate'];geometry=ns['geometry']

def root_spd(C,power):
 C=(C+C.T)/2;w,U=np.linalg.eigh(C)
 floor=max(1e-8,1e-6*np.trace(C)/len(w));w=np.maximum(w,floor)
 return (U*w**power)@U.T

def fit_map(E,L):
 a=LedoitWolf().fit(E);b=LedoitWolf().fit(L)
 S0=root_spd(a.covariance_,1);S1=root_spd(b.covariance_,1)
 half=root_spd(S0,.5);invhalf=root_spd(S0,-.5)
 A=invhalf@root_spd(half@S1@half,.5)@invhalf;A=(A+A.T)/2
 err=float(np.linalg.norm(A@S0@A.T-S1)/np.linalg.norm(S1))
 assert err<1e-5,err
 return a.location_,b.location_,S0,S1,A,float(a.shrinkage_),float(b.shrinkage_),err

def covariance(X):return np.cov(X,rowvar=False,bias=True)

BETA_GRID=np.array([0.,.25,.5,.75,1.])
def choose_beta(E,L,seed,repeats):
 rng=np.random.default_rng(seed);losses=[]
 for rep in range(repeats):
  ie=rng.permutation(len(E));il=rng.permutation(len(L));ne=len(E)//2;nl=len(L)//2
  a,b,S0,S1,A,_,_,_=fit_map(E[ie[:ne]],L[il[:nl]])
  C=covariance(E[ie[ne:]]);D=covariance(L[il[nl:]])
  fold_losses=[]
  for beta in BETA_GRID:
   transform=np.eye(20)+beta*(A-np.eye(20))
   fold_losses.append(float(np.linalg.norm(transform@C@transform.T-D)/np.linalg.norm(D)))
  losses.append(fold_losses)
 means=np.mean(losses,axis=0)
 chosen=int(np.argmin(means)) # Exact ties choose the smaller deformation.
 return float(BETA_GRID[chosen]),{'grid':BETA_GRID.tolist(),'mean_errors':means.tolist(),'per_split_errors':losses}


def optimize(anchor,tgt):
 pos=anchor>0;W=np.ascontiguousarray(V[:,pos]);x0=anchor[pos].astype(float)
 initial=np.linalg.norm(W@x0-tgt)
 if initial<1e-10:return anchor.copy(),True,False,0
 def fun(theta):
  f,g,_,_=evaluate(theta,W,x0,tgt);return f,g
 res=minimize(fun,np.zeros(20),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-10,'gtol':1e-6,'maxls':30})
 _,_,cand,_=evaluate(res.x,W,x0,tgt);cand=cand.astype(np.float32)
 residual=W@cand-tgt;delta=cand.astype(float)-x0
 loss=.5*(residual@residual+.1*(delta@delta))
 accepted=bool(np.isfinite(cand).all() and cand.min()>0 and loss<.5*initial**2 and np.linalg.norm(residual)<initial)
 result=anchor.copy()
 if accepted:result[pos]=cand
 return result,bool(res.success),accepted,int(res.nit)

model=joblib.load(FLOW/'fitted_neural_flow.joblib');V=model['pca_components']
gen=np.load(FLOW/'generation_parameters.npz');sources=gen['uniform_source_indices']
raw=ad.read_h5ad(FLOW/'neural_ot_E10.5.h5ad');rawX=np.asarray(raw.X)
scored=ad.read_h5ad(BEST/'neural_ot_decode_E10.5.h5ad');X=np.asarray(scored.X)
assert raw.var_names.equals(scored.var_names) and np.array_equal(rawX>0,X>0)
z={};labels={}
for stage in ['E8.5','E9.5']:
 a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad')
 assert a.var_names.equals(raw.var_names)
 z[stage]=np.asarray(sp.csr_matrix(a.X)@V.T)
 labels[stage]=a.obs['celltype'].astype(str).to_numpy()
 del a
original=z['E9.5'][sources];output_labels=labels['E9.5'][sources]
mask=np.isin(output_labels,model['types'])
oldtarget=gen['future_latent'][np.searchsorted(gen['union_source_indices'],sources)]
target=original.copy();fits={};reports=[];validation=[];selection_records={}
# Analytic identity and covariance matching checks on synthetic SPD matrices.
Q=np.diag(np.linspace(.2,2.,20));testA=root_spd(Q,-.5)@root_spd(root_spd(Q,.5)@Q@root_spd(Q,.5),.5)@root_spd(Q,-.5)
assert np.allclose(testA,np.eye(20),atol=1e-9)
assert np.array_equal(original+0*(oldtarget-original),original)
for ci,c in enumerate(model['types']):
 E=z['E8.5'][labels['E8.5']==c];L=z['E9.5'][labels['E9.5']==c]
 mu0,mu1,S0,S1,A,s0,s1,err=fit_map(E,L)
 beta,selection=choose_beta(E,L,SEED+1000+ci,5)
 selection_records[c]=selection
 A_beta=np.eye(20)+beta*(A-np.eye(20))
 hc=.5*min(len(E),len(L))/(min(len(E),len(L))+100)
 B_unbounded=np.eye(20)+hc*(np.eye(20)-np.linalg.inv(A_beta))
 eig,U=np.linalg.eigh((B_unbounded+B_unbounded.T)/2)
 clipped=np.clip(eig,.5,1.5);B=(U*clipped)@U.T
 rows=output_labels==c
 sample_mean=original[rows].mean(0)
 target[rows]=sample_mean+.5*(mu1-mu0)+(original[rows]-sample_mean)@B.T
 mean_preservation_error=float(np.linalg.norm(target[rows].mean(0)-sample_mean-.5*(mu1-mu0)))
 assert mean_preservation_error<1e-10
 all_future=mu1+.5*(mu1-mu0)+(L-mu1)@B.T
 # Shrunk covariances match analytically; raw empirical data need not match exactly after shrinkage.
 fits[c]={'mu0':mu0,'mu1':mu1,'S0':S0,'S1':S1,'A':A,'A_beta':A_beta,'beta':beta,'B':B,'h_cov':hc,'sample_mean':sample_mean}
 reports.append({'celltype':c,'beta':beta,'mean_preservation_error':mean_preservation_error,'n_early':len(E),'n_late':len(L),'shrinkage_early':s0,'shrinkage_late':s1,
 'covariance_map_relative_error':err,'eigenvalues_raw_min_max':[float(eig.min()),float(eig.max())],
 'eigenvalues_bounded_min_max':[float(clipped.min()),float(clipped.max())],'clipped_directions':int(np.sum(eig!=clipped)),
 'future_to_late_variance_trace_ratio':float(np.trace(covariance(all_future))/np.trace(covariance(L))),
 'mean_forecast_displacement':float(np.linalg.norm(.5*(mu1-mu0))),
 'observed_early_to_late_variance_trace_ratio':float(np.trace(covariance(L))/np.trace(covariance(E)))})
 rng=np.random.default_rng(SEED+2000+ci)
 for rep in range(5):
  ie=rng.permutation(len(E));il=rng.permutation(len(L));ne=len(E)//2;nl=len(L)//2
  e=E[ie[:ne]];l=L[il[:nl]];et=E[ie[ne:]];lt=L[il[nl:]]
  a,b,C0,C1,T,_,_,_=fit_map(e,l)
  fold_beta,fold_record=choose_beta(e,l,SEED+3000+ci*100+rep,3)
  T_beta=np.eye(20)+fold_beta*(T-np.eye(20))
  centered_full=et+b-a+(et-et.mean(0))@(T-np.eye(20)).T
  centered_adaptive=et+b-a+(et-et.mean(0))@(T_beta-np.eye(20)).T
  assert np.allclose(centered_adaptive.mean(0),(et+b-a).mean(0),atol=1e-10)
  for method,pred in [('identity',et),('mean_only',et+b-a),('gaussian_original',b+(et-a)@T.T),('gaussian_centered',centered_full),('gaussian_adaptive',centered_adaptive)]:
   cov_error=np.linalg.norm(covariance(pred)-covariance(lt))/np.linalg.norm(covariance(lt))
   mean_error=np.linalg.norm(pred.mean(0)-lt.mean(0))
   validation.append({'celltype':c,'repeat':rep,'method':method,'selected_beta':fold_beta,'inner_selection':fold_record if method=='gaussian_adaptive' else None,'covariance_relative_error':float(cov_error),'mean_error':float(mean_error)})
 print(c,'beta',beta,'shape range',reports[-1]['eigenvalues_bounded_min_max'],'variance ratio',reports[-1]['future_to_late_variance_trace_ratio'],flush=True)

values=X.copy();unique,first,inverse=np.unique(sources,return_index=True,return_inverse=True)
optimization=[];control_difference=0.
for j,r in enumerate(first):
 if not mask[r]:continue
 control,_,_,_=optimize(rawX[r],oldtarget[r]);control_difference=max(control_difference,float(np.max(np.abs(control-X[r]))))
 out,converged,accepted,iterations=optimize(rawX[r],target[r])
 same=np.flatnonzero(inverse==j)
 assert np.array_equal(target[same],np.repeat(target[r:r+1],len(same),axis=0))
 values[same]=out
 optimization.append({'source_index':int(sources[r]),'converged':converged,'accepted':accepted,'iterations':iterations})
assert control_difference<2e-6
assert np.array_equal(values>0,X>0) and np.array_equal(values[~mask],X[~mask])
assert np.isfinite(values).all() and values.min()>=0
sums=np.expm1(values.astype(float)).sum(1);assert np.allclose(sums,10000,rtol=1e-6)
oldgeo,_,_=geometry(X@V.T,original,oldtarget,mask)
newgeo,_,_=geometry(values@V.T,original,target,mask)
# Deliberately label that these compare different target coordinates.
features=np.argsort(X.var(0))[-200:];C=np.corrcoef(X[:,features],rowvar=False)
diag={'neural_decoder_to_neural_target':oldgeo,'gaussian_decoder_to_gaussian_target':newgeo,
 'warning':'Target coordinates differ; lower residual does NOT mean better forecast.',
 'mean_target_displacement_neural':float(np.linalg.norm(oldtarget[mask]-original[mask],axis=1).mean()),
 'mean_target_displacement_gaussian':float(np.linalg.norm(target[mask]-original[mask],axis=1).mean()),
 'mean_absolute_change_vs_scored':float(np.abs(values-X).mean()),'max_absolute_change_vs_scored':float(np.abs(values-X).max()),
 'top200_correlation_relative_change':float(np.linalg.norm(np.corrcoef(values[:,features],rowvar=False)-C)/np.linalg.norm(C)),
 'zero_fraction':float(np.mean(values==0)),'zero_support_equal_scored':True,
 'source_order_and_donors_unchanged':True,'no_target_change_control_max_abs_difference':control_difference,
 'inverse_log_sum_min_max':[float(sums.min()),float(sums.max())],
 'n_unique_shared_cells':len(optimization),'converged':sum(x['converged'] for x in optimization),'accepted':sum(x['accepted'] for x in optimization)}
joblib.dump(fits,OUT/'gaussian_maps.joblib')
(OUT/'shape_selection.json').write_text(json.dumps(selection_records,indent=2)+'\n')
np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=sources,donor_indices=gen['donor_indices'][np.searchsorted(gen['union_source_indices'],sources)],future_latent=target)
(OUT/'local_moment_validation.json').write_text(json.dumps({'scope':PLAN['local_validation'],'rows':validation},indent=2)+'\n')
(OUT/'optimization_audit.json').write_text(json.dumps(optimization,indent=2)+'\n')
dest=OUT/f'{NAME}_E10.5.h5ad';a=ad.AnnData(X=values,obs=raw.obs.copy(),var=raw.var.copy());a.write_h5ad(dest,compression='gzip',compression_opts=1)
check=ad.read_h5ad(dest);assert np.array_equal(check.X,values) and check.var_names.equals(raw.var_names) and not len(check.obs.columns)
manifest={**PLAN,'files':{NAME:{'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}},
 'diagnostics':diag,'type_parameters':reports,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'data/raw/T1/E8.5_RNA.h5ad',ROOT/'data/raw/T1/E9.5_RNA.h5ad',FLOW/'fitted_neural_flow.joblib',FLOW/'generation_parameters.npz',FLOW/'neural_ot_E10.5.h5ad',BEST/'neural_ot_decode_E10.5.h5ad',ROOT/'analysis/scripts/fit_decoder_t1.py']},
 'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','anndata','joblib']},
 'official_evaluation':'not_submitted; no API requests'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(diag,indent=2),flush=True)
