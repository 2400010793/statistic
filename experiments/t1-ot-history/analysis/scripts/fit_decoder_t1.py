"""Paired, constrained decoder correction of saved neural_ot predictions.

Only released E9.5 cells and an existing training-only neural forecast are read.
No target labels or scoreboard values enter the objective or parameter selection.
"""
from pathlib import Path
import hashlib, json, platform, time
import importlib.metadata
import numpy as np
import anndata as ad
import scipy.sparse as sp
from scipy.optimize import minimize
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'analysis/results/architecture_round4'
OUT=ROOT/'analysis/results/decoder_round6'
OUT.mkdir(parents=True,exist_ok=True)
NAME='neural_ot_decode'
REGULARIZATION=.1
LOG_GAIN_BOUND=float(np.log(2.))
PLAN={'seed':20261115,'round':6,'target':'E10.5',
 'models':{NAME:{'architecture':'Frozen neural OT forecast and donor support; PCA20 log-count tilt decoder with smooth bounded gains, expression trust penalty and exact row normalization'}},
 'paired_comparator':'architecture_round4/neural_ot_E10.5.h5ad',
 'fixed_components':['neural weights','PCA20 representation','future latent states','source cell indices and order','cell composition','donor indices','zero support'],
 'objective':'0.5*||V*x(theta)-z_future||^2 + 0.5*0.1*||x(theta)-x_old||^2',
 'parameterization':'On old positive support: u=log(2)*tanh(V_positive.T@theta/log(2)); c=10000*softmax(log(expm1(x_old))+u); x=log1p(c). Zeros remain exactly zero.',
 'regularization':REGULARIZATION,'pre_normalization_gain_bounds':[.5,2.],
 'post_normalization_gain_bounds_relative_normalized_old':[.25,4.],
 'optimizer':{'method':'L-BFGS-B','maxiter':100,'ftol':1e-10,'gtol':1e-6,'maxls':30},
 'initialization':'theta=0; explicit no-motion identity branch; keep old expression if float32 candidate fails objective improvement or target-distance improvement',
 'selection':'One parameter setting fixed before computation. No hyperparameter sweep and no new scored submission.',
 'scope':'Internal decoder consistency, not E10.5 forecast accuracy. No validation ground truth accessed.',
 'limitations':['The neural future target can be wrong even if decoding is accurate.',
 'Fixed positive support cannot express newly activated genes.',
 'Only same-name shared types are changed; other types remain unchanged.',
 'Global PCA20 does not capture all biological variation.',
 'Nonconvex optimization can stop before convergence; accepted solutions are checked against their starting objective.',
 'Joint gene dependence can change although zero support is fixed.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')

def evaluate(theta, W, old, target):
    h=W.T@theta
    t=np.tanh(h/LOG_GAIN_BOUND)
    u=LOG_GAIN_BOUND*t
    c=np.expm1(old)*np.exp(u)
    weights=c/c.sum(); normalized=10000*weights
    x=np.log1p(normalized)
    residual=W@x-target
    dx=x-old
    objective=.5*(residual@residual+REGULARIZATION*(dx@dx))
    grad_x=W.T@residual+REGULARIZATION*dx
    weighted=grad_x*normalized/(1+normalized)
    grad_u=weighted-weights*weighted.sum()
    grad_theta=W@(grad_u*(1-t*t))
    return float(objective),grad_theta,x,u

def summary(v):
    return {'mean':float(np.mean(v)),'median':float(np.median(v)),
            'p10':float(np.quantile(v,.1)),'p90':float(np.quantile(v,.9))}

def geometry(coords,original,target,mask):
    desired=target-original; realized=coords-original
    dn=np.linalg.norm(desired,axis=1)
    rn=np.linalg.norm(realized,axis=1)
    error=np.linalg.norm(coords-target,axis=1)
    cosine=np.sum(desired*realized,axis=1)/np.maximum(dn*rn,1e-12)
    return {'n_shared_rows':int(mask.sum()),'decoder_error_norm':summary(error[mask]),
       'decoder_error_over_wanted_motion':summary(error[mask]/dn[mask]),
       'direction_cosine':summary(cosine[mask]),
       'opposite_motion_fraction':float(np.mean(cosine[mask]<0)),
       'fraction_closer_than_original':float(np.mean(error[mask]<dn[mask]))},error,cosine

started=time.monotonic()
model=joblib.load(PREV/'fitted_neural_flow.joblib')
gen=np.load(PREV/'generation_parameters.npz')
old=ad.read_h5ad(PREV/'neural_ot_E10.5.h5ad')
X=np.asarray(old.X,dtype=np.float32)
V=model['pca_components']
late=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad')
assert old.var_names.equals(late.var_names)
Z=np.asarray(sp.csr_matrix(late.X)@V.T)
labels=late.obs['celltype'].astype(str).to_numpy()
source=gen['uniform_source_indices']
index=np.searchsorted(gen['union_source_indices'],source)
assert np.array_equal(gen['union_source_indices'][index],source)
target=gen['future_latent'][index]
original=Z[source]
shared=np.isin(labels[source],model['types'])
del late
values=X.copy()
unique,first,inverse=np.unique(source,return_index=True,return_inverse=True)
row_reports=[]; coefficients=np.zeros((len(unique),V.shape[0]))
# Verify analytic gradient and identity on one real positive-support problem.
r=int(np.flatnonzero(shared)[0]);pos=X[r]>0
W=np.ascontiguousarray(V[:,pos]);x0=X[r,pos].astype(np.float64)
theta=np.linspace(-.2,.2,V.shape[0])
f,grad,_,_=evaluate(theta,W,x0,target[r])
finite=[]
for j in range(len(theta)):
    step=np.zeros_like(theta);step[j]=1e-5
    finite.append((evaluate(theta+step,W,x0,target[r])[0]-evaluate(theta-step,W,x0,target[r])[0])/2e-5)
gradient_error=float(np.max(np.abs(np.array(finite)-grad)))
assert np.allclose(finite,grad,rtol=2e-4,atol=2e-6),(finite,grad)
identity_target=W@x0
assert np.linalg.norm(identity_target-W@x0)==0
identity_error=float(np.max(np.abs(evaluate(np.zeros(20),W,x0,identity_target)[2]-x0)))
assert identity_error<2e-6
print('Gradient check passed:',gradient_error,'normalization identity error:',identity_error,flush=True)

for u,r in enumerate(first):
    if not shared[r]: continue
    same=np.flatnonzero(inverse==u)
    assert np.array_equal(X[same],np.repeat(X[r:r+1],len(same),axis=0))
    assert np.array_equal(target[same],np.repeat(target[r:r+1],len(same),axis=0))
    pos=X[r]>0
    W=np.ascontiguousarray(V[:,pos]);x0=X[r,pos].astype(np.float64)
    initial_residual=W@x0-target[r]
    initial_error=float(np.linalg.norm(initial_residual))
    initial_loss=.5*initial_error**2
    if initial_error<1e-10:
        row_reports.append({'source_index':int(source[r]),'output_row':int(r),'accepted':False,'reason':'identity','iterations':0})
        continue
    def fun(theta):
        f,g,_,_=evaluate(theta,W,x0,target[r]);return f,g
    result=minimize(fun,np.zeros(V.shape[0]),jac=True,method='L-BFGS-B',options={k:v for k,v in PLAN['optimizer'].items() if k!='method'})
    _,_,candidate,loggain=evaluate(result.x,W,x0,target[r])
    candidate=candidate.astype(np.float32)
    residual=W@candidate.astype(np.float64)-target[r]
    change=candidate.astype(np.float64)-x0
    loss=.5*(residual@residual+REGULARIZATION*(change@change))
    accepted=bool(np.isfinite(candidate).all() and candidate.min()>0 and loss<initial_loss and np.linalg.norm(residual)<initial_error)
    if accepted:
        coefficients[u]=result.x
        for row in same: values[row,pos]=candidate
    row_reports.append({'source_index':int(source[r]),'output_row':int(r),'celltype':str(labels[source[r]]),
       'accepted':accepted,'converged':bool(result.success),'termination':str(result.message),
       'iterations':int(result.nit),'initial_objective':initial_loss,'candidate_objective':float(loss),
       'initial_error':initial_error,'candidate_error':float(np.linalg.norm(residual)),
       'log_gain_max_abs':float(np.max(np.abs(loggain)))})
    if len(row_reports)%100==0:
        print('Optimized',len(row_reports),'unique shared cells; elapsed seconds',round(time.monotonic()-started,1),flush=True)

assert np.isfinite(values).all() and values.min()>=0
assert np.array_equal(values==0,X==0)
assert np.array_equal(values[~shared],X[~shared])
invsum=np.expm1(values.astype(np.float64)).sum(1)
assert np.allclose(invsum,10000,rtol=1e-6)
old_coords=np.asarray(X@V.T);new_coords=np.asarray(values@V.T)
before,eb,cb=geometry(old_coords,original,target,shared)
after,ea,ca=geometry(new_coords,original,target,shared)
assert np.all(ea[shared]<=eb[shared]+1e-6)
features=np.argsort(X.var(0))[-200:]
oldcorr=np.corrcoef(X[:,features],rowvar=False)
newcorr=np.corrcoef(values[:,features],rowvar=False)
nonzero=X>0
ratios=np.expm1(values[nonzero].astype(np.float64))/np.expm1(X[nonzero].astype(np.float64))
assert ratios.min()>=.25-1e-5 and ratios.max()<=4+1e-5
verification={'gradient_finite_difference_max_absolute_error':gradient_error,
 'normalization_identity_max_absolute_error':identity_error,
 'exact_identity_branch_implemented':True,'zero_support_bitwise_equal':True,
 'unshared_cells_bitwise_equal':True,'source_cell_order_fixed':True,
 'inverse_log_sum_min_max':[float(invsum.min()),float(invsum.max())],
 'positive_inverse_log_ratio_min_max':[float(ratios.min()),float(ratios.max())],
 'mean_absolute_expression_change_vs_old':float(np.mean(np.abs(values-X))),
 'max_absolute_expression_change_vs_old':float(np.max(np.abs(values-X))),
 'top200_correlation_relative_change_vs_old':float(np.linalg.norm(newcorr-oldcorr)/np.linalg.norm(oldcorr)),
 'n_unique_shared_cells':len(row_reports),'accepted_unique_cells':sum(r['accepted'] for r in row_reports),
 'converged_unique_cells':sum(r.get('converged',False) for r in row_reports),
 'zero_fraction':float(np.mean(values==0))}
np.savez_compressed(OUT/'decoder_parameters.npz',source_indices=source,unique_source_indices=unique,
 coefficients=coefficients,future_latent=target,donor_indices=gen['donor_indices'][index])
(OUT/'optimization_audit.json').write_text(json.dumps({'verification':verification,'cells':row_reports},indent=2)+'\n')
comparison={'scope':'Internal consistency in training PCA20, not E10.5 accuracy. Same 2000 sampled cells.',
 'before':before,'after':after,'by_type':[]}
for c in model['types']:
    m=labels[source]==c
    comparison['by_type'].append({'celltype':str(c),'n':int(m.sum()),
       'before_error_mean':float(eb[m].mean()),'after_error_mean':float(ea[m].mean()),
       'before_cosine_median':float(np.median(cb[m])),'after_cosine_median':float(np.median(ca[m]))})
(OUT/'decoder_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
dest=OUT/f'{NAME}_E10.5.h5ad'
output=ad.AnnData(X=values,obs=old.obs.copy(),var=old.var.copy())
output.write_h5ad(dest,compression='gzip',compression_opts=1)
check=ad.read_h5ad(dest)
assert check.shape==old.shape and check.var_names.equals(old.var_names)
assert len(check.obs.columns)==0 and np.array_equal(check.X,values)
manifest={**PLAN,'files':{NAME:{'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}},
 'diagnostics':verification,'geometry':comparison,'elapsed_seconds':time.monotonic()-started,
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
 PREV/'fitted_neural_flow.joblib',PREV/'generation_parameters.npz',PREV/'neural_ot_E10.5.h5ad',ROOT/'data/raw/T1/E9.5_RNA.h5ad']},
 'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','anndata','h5py','joblib']},
 'official_evaluation':'not_submitted'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
fig,axs=plt.subplots(1,2,figsize=(10,4.3))
axs[0].scatter(eb[shared],ea[shared],s=7,alpha=.4)
limit=max(eb[shared].max(),ea[shared].max())
axs[0].plot([0,limit],[0,limit],'k--',lw=1)
axs[0].set_xlabel('Old decoder error in PCA20');axs[0].set_ylabel('New decoder error in PCA20')
axs[1].hist(cb[shared],bins=np.linspace(-1,1,31),alpha=.5,label='Old')
axs[1].hist(ca[shared],bins=np.linspace(-1,1,31),alpha=.5,label='Corrected')
axs[1].set_xlabel('Cosine: realized vs planned motion');axs[1].set_ylabel('Cells');axs[1].legend()
fig.suptitle('Frozen neural forecast; decoder consistency, not target accuracy')
fig.tight_layout();fig.savefig(OUT/'decoder_comparison.png',dpi=170);plt.close(fig)
print(json.dumps({'before':before,'after':after,'verification':verification},indent=2),flush=True)
