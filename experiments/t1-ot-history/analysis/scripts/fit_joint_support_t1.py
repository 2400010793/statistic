"""Offline joint-moment support extension of the scored decoder; no API calls."""
from pathlib import Path
import ast,hashlib,json,time
import numpy as np
import scipy.sparse as sp
from scipy.special import logit,expit
from scipy.optimize import minimize
from sklearn.neighbors import NearestNeighbors
import anndata as ad
import joblib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/results/support_round8';OUT.mkdir(exist_ok=True,parents=True)
PRIOR=ROOT/'analysis/results/decoder_round6';FLOW=ROOT/'analysis/results/architecture_round4'
NAME='neural_joint_support';SEED=20261116
PLAN={'name':NAME,'seed':SEED,'scope':'Offline only; no submissions, no format API calls, no new-seed official comparisons. Round8 follows mechanistic audit of round7.',
 'models':{NAME:{'architecture':'Frozen neural flow with training-stable detection residuals, bounded neighbor support edits and constrained decoder'}},
 'fixed':['scored candidate source cells and order','composition','neural flow','future PCA20 targets','PCA representation'],
 'joint_mean_gate':'Require stable observed mean and detection directions to agree, and the current prediction to still need that signed mean change. Rank edits by reliable residual mean effect, not logit magnitude. Cap total direct edit mass at that residual before normalization.',
 'detection':'Jeffreys logit drift; positive-part reliability max(0,1-variance/drift^2); previous type lambda; >=90% agreement in ten repeated two-half splits; >=10 positives and >=1% detection at each stage.',
 'variance':'Delta-method logit variance 1/(k+.5)+1/(n-k+.5), summed over stages.',
 'avoid_double_counting':'Forecast count anchored to original source sample, not donor predictions. Only supply remaining change toward that count in the training-supported direction. Never add a full second expression drift.',
 'budget':'Per-gene change capped at ceil(0.1*n_type); each cell at most ceil(0.05*old_nonzero_count) support flips; prioritize reliable genes.',
 'activation':'K15 original-source neighbors excluding source; require >=20% positive neighbors; initialize conditional positive mean without exceeding residual mean budget.',
 'deactivation':'Remove weakest positive values first subject to cell flip budget.',
 'decoder':'Same .1 expression trust penalty and smooth 0.5-2 gains; anchor to the original unrefined neural expression with proposed support, not a second refinement of the scored candidate. No-op rows stay bitwise unchanged. Reconstruct scored output as a no-support-change control.',
 'validation':'Five separate within-stage half splits; fit drift/reliability using train halves only, compare to noisy held-out stage differences. Diagnostic of estimated differences, NOT temporal forecast validation.',
 'limitations':['Fixed future target may conflict with detection trend.','No embryo-level metadata; cell halves do not control batch or biological replicate effects.','Unmatched types remain unchanged.','Duplicate source cells can acquire different support through finite-population allocation.','Local checks do not establish improved official score.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
# Reuse only the pure, already gradient-checked optimizer objective, without executing its training script.
tree=ast.parse((ROOT/'analysis/scripts/fit_decoder_t1.py').read_text())
ns={'np':np,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
exec(compile(ast.Module(body=[node],type_ignores=[]),'decoder_objective','exec'),ns)
evaluate=ns['evaluate']
def drift(k0,n0,k1,n1):
 d=logit((k1+.5)/(n1+1))-logit((k0+.5)/(n0+1))
 var=1/(k0+.5)+1/(n0-k0+.5)+1/(k1+.5)+1/(n1-k1+.5)
 reliability=np.maximum(0,1-var/np.maximum(d*d,1e-12))
 return d,reliability

a0=ad.read_h5ad(ROOT/'data/raw/T1/E8.5_RNA.h5ad');a1=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad')
old=ad.read_h5ad(PRIOR/'neural_ot_decode_E10.5.h5ad');X=np.asarray(old.X);values=X.copy()
raw=ad.read_h5ad(FLOW/'neural_ot_E10.5.h5ad');rawX=np.asarray(raw.X)
assert raw.var_names.equals(old.var_names) and np.array_equal(rawX>0,X>0)
assert a0.var_names.equals(a1.var_names) and a1.var_names.equals(old.var_names)
E=sp.csr_matrix(a0.X);L=sp.csr_matrix(a1.X)
e0=a0.obs['celltype'].astype(str).to_numpy();e1=a1.obs['celltype'].astype(str).to_numpy()
B0=E.copy();B0.data=np.ones_like(B0.data);B1=L.copy();B1.data=np.ones_like(B1.data)
model=joblib.load(FLOW/'fitted_neural_flow.joblib');gen=np.load(FLOW/'generation_parameters.npz')
V=model['pca_components'];Z=np.asarray(L@V.T);sources=gen['uniform_source_indices'];labels=e1[sources]
ix_union=np.searchsorted(gen['union_source_indices'],sources);target=gen['future_latent'][ix_union]
base=L[sources].toarray();shared=np.isin(labels,model['types'])
eda=json.loads((ROOT/'analysis/results/data_patterns/training_patterns.json').read_text())
rng=np.random.default_rng(SEED);audit=[];parameters=[];cv=[];mean_parameters=[]
for c in model['types']:
 i0=np.flatnonzero(e0==c);i1=np.flatnonzero(e1==c);rows=np.flatnonzero(labels==c)
 n0=len(i0);n1=len(i1);n=len(rows)
 k0=np.asarray(B0[i0].sum(0)).ravel().astype(float);k1=np.asarray(B1[i1].sum(0)).ravel().astype(float)
 d,rel=drift(k0,n0,k1,n1)
 eligible=(k0>=10)&(k1>=10)&(k0/n0>=.01)&(k1/n1>=.01)
 mean0=np.asarray(E[i0].mean(0)).ravel().astype(float);mean1=np.asarray(L[i1].mean(0)).ravel().astype(float)
 delta_mean=mean1-mean0
 var0=np.maximum(0,np.asarray(E[i0].power(2).mean(0)).ravel()-mean0**2)*n0/(n0-1)
 var1=np.maximum(0,np.asarray(L[i1].power(2).mean(0)).ravel()-mean1**2)*n1/(n1-1)
 mean_reliability=np.maximum(0,1-(var0/n0+var1/n1)/np.maximum(delta_mean**2,1e-12))
 mean_agreement=np.zeros(len(d))
 agreement=np.zeros(len(d))
 for repeat in range(10):
  r0=rng.permutation(i0);r1=rng.permutation(i1);h0=n0//2;h1=n1//2
  u0=np.asarray(B0[r0[:h0]].sum(0)).ravel();u1=np.asarray(B1[r1[:h1]].sum(0)).ravel()
  da,_=drift(u0,h0,u1,h1);db,_=drift(k0-u0,n0-h0,k1-u1,n1-h1)
  sum0=np.asarray(E[r0[:h0]].sum(0)).ravel();sum1=np.asarray(L[r1[:h1]].sum(0)).ravel()
  ma=sum1/h1-sum0/h0
  mb=(mean1*n1-sum1)/(n1-h1)-(mean0*n0-sum0)/(n0-h0)
  mean_agreement+=((np.sign(ma)==np.sign(delta_mean))&(np.sign(mb)==np.sign(delta_mean)))/10
  agreement+=((np.sign(da)==np.sign(d))&(np.sign(db)==np.sign(d)))/10
 stable=eligible&(agreement>=.9-1e-8)&(rel>0)
 rec=next(r for r in eda['shared_types'] if r['celltype']==c)
 lam=.5*max(0,rec['split_delta_correlation']['median'])*min(n0,n1)/(min(n0,n1)+100)
 # Independent train/held-out cell partitions to check statistical drift estimation.
 cv_rng=np.random.default_rng(SEED+100+model['types'].index(c))
 for repeat in range(5):
  r0=cv_rng.permutation(i0);r1=cv_rng.permutation(i1);h0=n0//2;h1=n1//2
  u0=np.asarray(B0[r0[:h0]].sum(0)).ravel();u1=np.asarray(B1[r1[:h1]].sum(0)).ravel()
  dt,rt=drift(u0,h0,u1,h1);dv,_=drift(k0-u0,n0-h0,k1-u1,n1-h1)
  # Feature selection depends only on training half.
  mask=(u0>=5)&(u1>=5)&(u0/h0>=.01)&(u1/h1>=.01)
  for name,pred in [('zero',np.zeros_like(dt)),('raw',dt),('reliability',rt*dt)]:
   cv.append({'celltype':c,'repeat':repeat,'method':name,'n_genes':int(mask.sum()),'heldout_drift_MSE':float(np.mean((pred[mask]-dv[mask])**2))})
 count0=(base[rows]>0).sum(0);current=(X[rows]>0).sum(0)
 extrap=lam*rel*d*stable
 desired=np.clip(np.rint(expit(logit((count0+.5)/(n+1))+extrap)*(n+1)-.5),0,n).astype(int)
 # Already achieved changes are not reapplied or reversed.
 diff=np.where(d>0,np.maximum(desired-current,0),np.minimum(desired-current,0))*stable
 mean_target=np.maximum(0,base[rows].mean(0)+lam*mean_reliability*delta_mean)
 mean_residual=mean_target-X[rows].mean(0)
 mean_stable=(mean_agreement>=.9-1e-8)&(mean_reliability>0)
 joint=mean_stable&(np.sign(delta_mean)==np.sign(d))&(np.sign(mean_residual)==np.sign(d))
 before_joint=int(np.count_nonzero(diff))
 diff=diff*joint
 diff=np.clip(diff,-int(np.ceil(.1*n)),int(np.ceil(.1*n)))
 gene_budget=np.abs(mean_residual)*n
 priority=np.abs(mean_residual)*mean_reliability*rel*stable*joint
 mean_parameters.append((delta_mean,mean_reliability,mean_agreement,mean_target,mean_residual,joint))
 budgets=np.ceil(.05*(X[rows]>0).sum(1)).astype(int);used=np.zeros(n,dtype=int)
 neighbors=NearestNeighbors(n_neighbors=min(16,n1),algorithm='brute').fit(Z[i1])
 nearest=neighbors.kneighbors(Z[sources[rows]],return_distance=False)
 near=[i1[ids][i1[ids]!=sources[rows[j]]][:15] for j,ids in enumerate(nearest)]
 rr=np.repeat(np.arange(n),[len(ids) for ids in near]);cc=np.concatenate(near)
 W=sp.csr_matrix((np.concatenate([np.full(len(ids),1/len(ids)) for ids in near]),(rr,cc)),shape=(n,L.shape[0]))
 mean=(W@L).toarray();p=(W@B1).toarray()
 positive=np.divide(mean,p,out=np.zeros_like(mean),where=p>0)
 arr=X[rows].copy();act=off=0
 spent=np.zeros(len(d))
 for g in np.argsort(-priority,kind='stable'):
  delta=int(diff[g])
  if delta==0:continue
  if delta>0:
   cand=np.flatnonzero((arr[:,g]==0)&(p[:,g]>=.2-1e-7)&(used<budgets))
   ranked=cand[np.argsort(-mean[cand,g],kind='stable')]
   chosen=[]
   for j in ranked:
    cost=float(positive[j,g])
    if cost<=gene_budget[g]-spent[g]+1e-10:
     chosen.append(j);spent[g]+=cost
    if len(chosen)>=delta:break
   chosen=np.asarray(chosen,dtype=int)
   arr[chosen,g]=positive[chosen,g];act+=len(chosen)
  else:
   cand=np.flatnonzero((arr[:,g]>0)&(used<budgets))
   ranked=cand[np.argsort(arr[cand,g],kind='stable')]
   chosen=[]
   for j in ranked:
    cost=float(arr[j,g])
    if cost>gene_budget[g]-spent[g]+1e-10:break
    chosen.append(j);spent[g]+=cost
    if len(chosen)>=-delta:break
   chosen=np.asarray(chosen,dtype=int)
   arr[chosen,g]=0;off+=len(chosen)
  used[chosen]+=1
 assert np.all(spent<=gene_budget+1e-8)
 before_count=(arr>0).sum(0)
 # Normalize changed rows before the identical constrained expression objective.
 for j,row in enumerate(rows):
  if not used[j]:continue
  counts=np.expm1(arr[j].astype(float));arr[j]=np.log1p(counts*(10000/counts.sum())).astype(np.float32)
 values[rows]=arr
 parameters.append((d,rel,agreement,stable,desired,diff,before_count))
 audit.append({'celltype':c,'n':n,'eligible_genes':int(eligible.sum()),'stable_genes':int(stable.sum()),
  'activated_entries':act,'deactivated_entries':off,'changed_rows':int((used>0).sum()),
  'requested_genes_before_joint_gate':before_joint,'requested_genes_after_joint_gate':int(np.count_nonzero(diff)),
  'direct_edit_mass':float(spent.sum()),'requested_flips':int(np.abs(diff).sum()),'performed_flips':int(used.sum()),
  'max_fraction_old_positive_count_flipped':float(np.max(used/np.maximum((X[rows]>0).sum(1),1)))})
 print(audit[-1],flush=True)

support=values>0;intermediate=values.copy();optimization=[]
changed=np.any(support!=(X>0),axis=1)
control_max_difference=0.
def optimize(anchor,tgt):
 W=np.ascontiguousarray(V[:,anchor>0]);x0=anchor[anchor>0].astype(float)
 initial=np.linalg.norm(W@x0-tgt);initial_loss=.5*initial**2
 def fun(t):
  f,g,_,_=evaluate(t,W,x0,tgt);return f,g
 res=minimize(fun,np.zeros(20),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-10,'gtol':1e-6,'maxls':30})
 _,_,candidate,_=evaluate(res.x,W,x0,tgt);candidate=candidate.astype(np.float32)
 residual=W@candidate-tgt;dx=candidate-x0
 loss=.5*(residual@residual+.1*(dx@dx))
 accepted=bool(loss<initial_loss and np.linalg.norm(residual)<initial)
 output=anchor.copy()
 if accepted:output[anchor>0]=candidate
 return output,res,accepted,float(initial)
# Pure no-support-change control: the identical optimizer must reproduce the scored model.
for r in np.flatnonzero(shared):
 control,_,_,_=optimize(rawX[r],target[r])
 control_max_difference=max(control_max_difference,float(np.max(np.abs(control-X[r]))))
assert control_max_difference<2e-6,control_max_difference
for r in np.flatnonzero(changed):
 anchor=rawX[r].copy();anchor[~support[r]]=0
 activated=support[r]&(rawX[r]==0)
 anchor[activated]=intermediate[r,activated]
 counts=np.expm1(anchor.astype(float));anchor=np.log1p(counts*(10000/counts.sum())).astype(np.float32)
 values[r],res,accepted,initial=optimize(anchor,target[r])
 optimization.append({'row':int(r),'converged':bool(res.success),'accepted':accepted,'initial_error':initial,'final_error':float(np.linalg.norm(V@values[r]-target[r]))})
assert np.array_equal(values>0,support)
assert np.array_equal(values[~changed],X[~changed])
assert np.array_equal(values[~shared],X[~shared])
assert np.isfinite(values).all() and values.min()>=0
sums=np.expm1(values.astype(float)).sum(1);assert np.allclose(sums,10000,rtol=1e-6)
original=Z[sources];motion=target-original;norm=np.linalg.norm(motion,axis=1)
geometry={}
for name,array in [('scored_model',X),('support_only',intermediate),('support_plus_decoder',values)]:
 coords=array@V.T;err=np.linalg.norm(coords-target,axis=1);actual=coords-original
 cosine=np.sum(actual*motion,axis=1)/np.maximum(np.linalg.norm(actual,axis=1)*norm,1e-12)
 geometry[name]={'mean_error':float(err[shared].mean()),'median_direction_cosine':float(np.median(cosine[shared])),
 'opposite_direction_fraction':float(np.mean(cosine[shared]<0)), 'zero_fraction':float(np.mean(array==0))}
features=np.argsort(X.var(0))[-200:];C=np.corrcoef(X[:,features],rowvar=False)
diag={'geometry':geometry,'changed_rows':int(changed.sum()),'activated_entries':int(((X==0)&(values>0)).sum()),
 'deactivated_entries':int(((X>0)&(values==0)).sum()),'mean_absolute_change':float(np.abs(values-X).mean()),
 'top200_correlation_relative_change':float(np.linalg.norm(np.corrcoef(values[:,features],rowvar=False)-C)/np.linalg.norm(C)),
 'max_absolute_change':float(np.abs(values-X).max()),'inverse_log_sum_min_max':[float(sums.min()),float(sums.max())],
 'optimizer_converged':sum(r['converged'] for r in optimization),'optimizer_accepted':sum(r['accepted'] for r in optimization),
 'no_support_change_control_max_abs_difference_vs_scored':control_max_difference}
np.savez_compressed(OUT/'mean_parameters.npz',types=model['types'],
 delta_mean=np.array([p[0] for p in mean_parameters]),reliability=np.array([p[1] for p in mean_parameters]),
 agreement=np.array([p[2] for p in mean_parameters]),target_mean=np.array([p[3] for p in mean_parameters]),
 residual_mean=np.array([p[4] for p in mean_parameters]),joint_gate=np.array([p[5] for p in mean_parameters]))
np.savez_compressed(OUT/'fit_parameters.npz',types=model['types'],source_indices=sources,
 drift=np.array([p[0] for p in parameters]),reliability=np.array([p[1] for p in parameters]),
 agreement=np.array([p[2] for p in parameters]),stable=np.array([p[3] for p in parameters]),
 target_counts=np.array([p[4] for p in parameters]),requested_count_change=np.array([p[5] for p in parameters]),
 actual_counts=np.array([p[6] for p in parameters]))
(OUT/'local_validation.json').write_text(json.dumps({'scope':PLAN['validation'],'rows':cv},indent=2)+'\n')
(OUT/'optimization_audit.json').write_text(json.dumps(optimization,indent=2)+'\n')
dest=OUT/f'{NAME}_E10.5.h5ad';out=ad.AnnData(X=values,obs=old.obs.copy(),var=old.var.copy())
out.write_h5ad(dest,compression='gzip',compression_opts=1)
check=ad.read_h5ad(dest);assert np.array_equal(check.X,values) and check.var_names.equals(old.var_names) and not len(check.obs.columns)
manifest={**PLAN,'diagnostics':diag,'type_parameters':audit,'files':{NAME:{'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}},
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'data/raw/T1/E8.5_RNA.h5ad',ROOT/'data/raw/T1/E9.5_RNA.h5ad',PRIOR/'neural_ot_decode_E10.5.h5ad',FLOW/'neural_ot_E10.5.h5ad',FLOW/'fitted_neural_flow.joblib',FLOW/'generation_parameters.npz',ROOT/'analysis/scripts/fit_decoder_t1.py',ROOT/'analysis/results/data_patterns/training_patterns.json']},
 'official_evaluation':'not_submitted; no API calls this round'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(diag,indent=2),flush=True)
