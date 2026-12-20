"""Type-conditional OT-supervised neural flow, with/without density-ratio growth.
Only E8.5/E9.5. Neural regression validation is NOT temporal validation.
"""
from pathlib import Path
import json, hashlib, copy
import numpy as np
import anndata as ad
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, expit
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/results/architecture_round4'
OUT.mkdir(exist_ok=True,parents=True)
SEED=20261115
rng=np.random.default_rng(SEED)
PLAN={'seed':SEED,'round':4,'target':'E10.5','models':{
 'neural_ot':{'architecture':'Conditional 64x64 MLP autonomous flow matched to entropy-OT barycentric pairs in training PCA20; donor-residual sparse decoder; uniform E9.5 composition in expectation'},
 'neural_ot_growth':{'architecture':'Same neural OT flow and decoder plus cross-fitted stage density-ratio resampling; bounded square-root density ratio'}},
 'selection':'Two candidates fixed before round-4 scores; exploratory after six P2 results.',
 'ot':{'max_anchors_each_type_stage':384,'epsilon_fraction_median_squared_distance':.1,'max_iterations':2000,'marginal_tolerance':1e-6},
 'flow':{'hidden':[64,64],'alpha':.001,'batch':256,'max_epochs':120,'patience_epochs':20,'duration':.5,'euler_steps':8,'interpolation_points_per_pair':4,'validation':'20% late anchors withheld from regression training, including all their interpolated points; transport labels/PCA use training stages; not temporal validation'},
 'decoder':{'nearest_donors':5,'residual_multiplier':.5,'positive_gain_bounds':[.5,2],'normalization':'expm1 row sum 10000 then log1p; unshared types unchanged'},
 'growth':{'folds':5,'classifier':'HistGradientBoosting, 100 trees, 15 leaves, min leaf 100, l2=5, equal stage priors','log_ratio_clip':float(np.log(4)),'exponent':.5,'loss':'weighted binary log loss predicting stage; OOF odds estimate p(E9.5 state)/p(E8.5 state)'},
 'n_output':2000,'training_inputs':['T1/E8.5_RNA.h5ad','T1/E9.5_RNA.h5ad'],
 'loss':'OT: <P,C> + epsilon sum P(log P-1), uniform marginal constraints. MLP: squared velocity error plus L2 penalty. Target velocity = late anchor minus conditional OT early barycenter.',
 'limitations':['Only two stages: continuation of a fitted flow is an assumption.','No real lineage pairs; OT associations are model-generated.','Barycentric OT can bias velocities toward population expansion.','Neural validation checks regression on derived labels, not future embryo prediction.','Stage classifier may capture dissection/batch changes, not biological growth.','PCA20 was fitted in round2 from 3000 released training cells.','Unshared type velocities zero; growth variant may alter their proportions.','New pair uses common resampling uniforms, not the earlier fixed 2000-cell sample.','No published leading-team architecture was verified; this is not a reproduction of a winning entry.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
pca=np.load(ROOT/'analysis/results/update_round2/fit_parameters.npz')
V=pca['components'].astype(np.float64)
objects={};zs={};labels={}
for stage in ['E8.5','E9.5']:
 a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad')
 X=sp.csr_matrix(a.X)
 zs[stage]=np.asarray(X@V.T)
 labels[stage]=a.obs['celltype'].astype(str).to_numpy()
 if stage=='E9.5': late=a;source=X
 else: early_genes=a.var_names.copy()
 print('Projected',stage,flush=True)
assert early_genes.equals(late.var_names)
shared=sorted(set(labels['E8.5'])&set(labels['E9.5']))
scale=np.std(np.concatenate(list(zs.values())),axis=0)
scale=np.maximum(scale,.1)
center=np.mean(np.concatenate(list(zs.values())),axis=0)
inputs=[];targets=[];trainmask=[];ot_reports=[];caps={};fitpairs={}
for k,c in enumerate(shared):
 i0=np.flatnonzero(labels['E8.5']==c);i1=np.flatnonzero(labels['E9.5']==c)
 i0=np.sort(rng.choice(i0,min(384,len(i0)),replace=False));i1=np.sort(rng.choice(i1,min(384,len(i1)),replace=False))
 A=zs['E8.5'][i0];B=zs['E9.5'][i1]
 C=cdist(A,B,'sqeuclidean');eps=.1*np.median(C[C>0]);K=-C/eps
 u=np.zeros(len(A));v=np.zeros(len(B));err=np.inf
 for iteration in range(2000):
  u=-np.log(len(A))-logsumexp(K+v[None,:],axis=1)
  v=-np.log(len(B))-logsumexp(K+u[:,None],axis=0)
  if iteration%25==0:
   P=np.exp(K+u[:,None]+v[None,:]);err=max(np.max(np.abs(P.sum(1)-1/len(A))),np.max(np.abs(P.sum(0)-1/len(B))))
   if err<1e-6:break
 P=np.exp(K+u[:,None]+v[None,:])
 assert err<1e-5,'OT marginal convergence failed'
 ancestor=(P.T@A)/P.sum(0)[:,None];velocity=B-ancestor
 caps[c]=float(np.quantile(np.linalg.norm(velocity,axis=1),.95))
 valid=np.zeros(len(B),dtype=bool);valid[rng.choice(len(B),max(1,len(B)//5),replace=False)]=True
 times=np.column_stack([np.zeros(len(B)),rng.uniform(size=(len(B),2)),np.ones(len(B))])
 points=ancestor[:,None,:]+times[:,:,None]*velocity[:,None,:]
 onehot=np.zeros((len(B)*4,len(shared)));onehot[:,k]=1
 inputs.append(np.concatenate([(points.reshape(-1,20)-center)/scale,onehot],axis=1).astype(np.float32))
 targets.append(np.repeat(velocity/scale,4,axis=0).astype(np.float32));trainmask.append(np.repeat(~valid,4))
 fitpairs[c]={'early_indices':i0,'late_indices':i1,'ancestor':ancestor,'velocity':velocity,'regression_validation_anchor':valid}
 ot_reports.append({'type':c,'n0':len(A),'n1':len(B),'epsilon':float(eps),'iterations':iteration+1,'marginal_error':float(err),'transport_cost':float(np.sum(P*C)),'velocity_cap':caps[c]})
 print('OT',c,'error',err,flush=True)
del a,X
F=np.concatenate(inputs);Y=np.concatenate(targets);mask=np.concatenate(trainmask)
net=MLPRegressor(hidden_layer_sizes=(64,64),activation='tanh',solver='adam',alpha=.001,batch_size=256,learning_rate_init=.001,max_iter=1,random_state=SEED,shuffle=True)
best=np.inf;bestepoch=0;history=[]
for epoch in range(120):
 net.partial_fit(F[mask],Y[mask])
 val=float(np.mean((net.predict(F[~mask])-Y[~mask])**2))
 train=float(np.mean((net.predict(F[mask])-Y[mask])**2))
 history.append({'epoch':epoch+1,'training_mse':train,'derived_label_validation_mse':val})
 if val<best-1e-6: best=val;bestepoch=epoch+1;bestnet=copy.deepcopy(net)
 if epoch%10==0:print('MLP',epoch+1,'train',train,'validation',val,flush=True)
 if epoch+1-bestepoch>=20:break
net=bestnet
zero_loss=float(np.mean(Y[~mask]**2))
print('Selected epoch',bestepoch,'validation',best,'zero-velocity loss',zero_loss,flush=True)
joblib.dump({'network':net,'center':center,'scale':scale,'types':shared,'caps':caps,'pca_components':V,'pairs':fitpairs},OUT/'fitted_neural_flow.joblib')

# Cross-fitted density ratios; data-derived composition hypothesis independent of OT.
Z=np.concatenate(list(zs.values()));stage_y=np.concatenate([np.zeros(len(zs['E8.5'])),np.ones(len(zs['E9.5']))]).astype(int)
prob=np.empty(len(Z));fold_models=[]
for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(Z,stage_y)):
 clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=5,learning_rate=.05,random_state=SEED+fold,early_stopping=False)
 counts=np.bincount(stage_y[tr]);sw=len(tr)/(2*counts[stage_y[tr]])
 clf.fit(Z[tr],stage_y[tr],sample_weight=sw);prob[te]=clf.predict_proba(Z[te])[:,1];fold_models.append(clf)
 print('Density fold',fold+1,flush=True)
logodds=np.log(np.clip(prob,1e-5,1-1e-5)/(1-np.clip(prob,1e-5,1-1e-5)))
lateweights=np.exp(.5*np.clip(logodds[len(zs['E8.5']):],-np.log(4),np.log(4)))
lateweights/=lateweights.mean()
joblib.dump(fold_models,OUT/'stage_classifiers.joblib')

# Use identical random uniforms and identical donor choices for overlapping anchors.
permutation=rng.permutation(late.n_obs);uniforms=rng.uniform(size=2000)
index_models={}
for name,weights in [('neural_ot',np.ones(late.n_obs)),('neural_ot_growth',lateweights)]:
 cdf=np.cumsum(weights[permutation]);cdf/=cdf[-1];cdf[-1]=1
 index_models[name]=permutation[np.searchsorted(cdf,uniforms)]
union=np.unique(np.concatenate(list(index_models.values())))
outvalues=np.empty((len(union),late.n_vars),dtype=np.float32)
donors=union.copy();future=zs['E9.5'][union].copy();decoder_reports=[]
for c in np.unique(labels['E9.5'][union]):
 ix=np.flatnonzero(labels['E9.5'][union]==c);src=union[ix]
 if c not in shared:
  outvalues[ix]=source[src].toarray();continue
 k=shared.index(c);position=zs['E9.5'][src].copy();onehot=np.zeros((len(src),len(shared)));onehot[:,k]=1
 for step in range(8):
  feat=np.concatenate([(position-center)/scale,onehot],axis=1).astype(np.float32)
  velocity=net.predict(feat)*scale
  norms=np.linalg.norm(velocity,axis=1)
  velocity*=np.minimum(1,caps[c]/np.maximum(norms,1e-12))[:,None]
  position+=.5/8*velocity
 future[ix]=position
 ref=np.flatnonzero(labels['E9.5']==c)
 dist=cdist(position,zs['E9.5'][ref],'sqeuclidean')
 near=np.argsort(dist,axis=1)[:,:min(5,len(ref))]
 choices=[]
 for j in range(len(src)):
  dd=dist[j,near[j]];temperature=max(float(np.median(dd)),1e-8)
  w=np.exp(-(dd-dd.min())/temperature);w/=w.sum()
  choices.append(ref[rng.choice(near[j],p=w)])
 chosen=np.array(choices);donors[ix]=chosen
 values=source[chosen].toarray()
 residual=(position-zs['E9.5'][chosen])@V
 gain=np.exp(np.clip(.5*residual/(values+.25),-np.log(2),np.log(2)))
 values=(values*gain).astype(np.float64)
 linear=np.expm1(values);linear*=10000/linear.sum(1,keepdims=True)
 decoded=np.log1p(linear).astype(np.float32)
 assert np.array_equal(decoded==0,source[chosen].toarray()==0)
 outvalues[ix]=decoded
 decoder_reports.append({'type':str(c),'n_anchors':len(src),'unique_donors':len(np.unique(chosen)),
   'mean_latent_displacement':float(np.linalg.norm(position-zs['E9.5'][src],axis=1).mean()),
   'mean_decoder_residual_norm':float(np.linalg.norm(position-zs['E9.5'][chosen],axis=1).mean())})
 print('Decoded',c,len(src),flush=True)
np.savez_compressed(OUT/'generation_parameters.npz',union_source_indices=union,donor_indices=donors,future_latent=future,
 uniform_source_indices=index_models['neural_ot'],growth_source_indices=index_models['neural_ot_growth'],density_oof_probability=prob,density_weights=lateweights)
manifest={**PLAN,'files':{},'diagnostics':{},'ot':ot_reports,'decoder':decoder_reports,
 'neural_fit':{'best_epoch':bestepoch,'validation_mse':best,'zero_velocity_validation_mse':zero_loss,'history':history},
 'density_fit':{'oof_auc':float(roc_auc_score(stage_y,prob)),'oof_log_loss':float(log_loss(stage_y,prob)),
    'effective_sample_size':float(lateweights.sum()**2/(lateweights@lateweights)),'weight_range':[float(lateweights.min()),float(lateweights.max())]},
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'parent_pca_sha256':hashlib.sha256((ROOT/'analysis/results/update_round2/fit_parameters.npz').read_bytes()).hexdigest()}
for name,indices in index_models.items():
 values=outvalues[np.searchsorted(union,indices)]
 assert np.isfinite(values).all() and values.min()>=0
 output=ad.AnnData(X=values,var=late.var.iloc[:,:0].copy())
 output.obs_names=[f'prediction_{i}' for i in range(2000)]
 dest=OUT/f'{name}_E10.5.h5ad';output.write_h5ad(dest,compression='gzip',compression_opts=1)
 check=ad.read_h5ad(dest);assert check.shape==(2000,32285) and check.var_names.equals(late.var_names) and len(check.obs.columns)==0
 assert np.array_equal(check.X,values)
 manifest['files'][name]={'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}
 manifest['diagnostics'][name]={'zero_fraction':float(np.mean(values==0)),
  'unique_source_cells':int(len(np.unique(indices))),'unique_donor_cells':int(len(np.unique(donors[np.searchsorted(union,indices)]))),
  'sum_expm1_quantiles':np.quantile(np.expm1(values.astype(np.float64)).sum(1),[0,.5,1]).tolist(),
  'type_counts':{str(c):int(np.sum(labels['E9.5'][indices]==c)) for c in np.unique(labels['E9.5'])}}
 print(name,manifest['diagnostics'][name],flush=True)
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
fig,axs=plt.subplots(1,2,figsize=(11,4))
axs[0].plot([x['epoch'] for x in history],[x['training_mse'] for x in history],label='Training')
axs[0].plot([x['epoch'] for x in history],[x['derived_label_validation_mse'] for x in history],label='Held-out anchors')
axs[0].axhline(zero_loss,color='gray',ls='--',label='Zero velocity');axs[0].set(xlabel='Epoch',ylabel='Scaled velocity MSE',title='OT-derived regression targets; not temporal validation');axs[0].legend()
axs[1].hist(lateweights,bins=40);axs[1].set(xlabel='Relative sampling weight',ylabel='E9.5 cells',title='Cross-fitted density-ratio growth hypothesis')
fig.tight_layout();fig.savefig(OUT/'fit_diagnostics.png',dpi=180);plt.close(fig)
