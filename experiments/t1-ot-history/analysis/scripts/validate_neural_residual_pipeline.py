"""Refit neural OT and the full decoder on five observed-stage training splits.
Evaluate frozen original-vs-half residual on disjoint cells; no future data/API.
"""
from pathlib import Path
import ast,copy,hashlib,json,time,platform,importlib.metadata
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist,pdist
from scipy.special import logsumexp
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
import joblib
import anndata as ad
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/neural_validation_round16';OUT.mkdir(parents=True,exist_ok=True)
SPLIT=ROOT/'analysis/results/validation_round11';SEED=20261122;METHODS=['original','half_residual'];METRICS=['gene_mean_rmse','de500_shift_rmse','direction_partial_rank','mmd2_eval_pca30','eval_covariance_relative_error','all_gene_pair_variogram_mse','hvg_pair_variogram_mse','detection_mae']
PLAN={'seed':SEED,'scope':'Known E8.5 -> E9.5 full pipeline on disjoint cell partitions, not E10.5 forecasting. No official evaluation.',
 'folds':5,'splits':'Reuse round11 stratified halves; model PCA20 verified trained only on each outer training pool. Refit OT, scaling, caps and MLP independently within each training fold.',
 'flow':'Same 64x64 tanh MLP; .1 median-distance Sinkhorn epsilon, <=384 anchors/type/stage; 4 points/pair; 20% late anchors for training-only stopping; <=120 epochs, patience20. Observed-stage forward duration1 with16 Euler steps, step size equal to future duration.5/8.',
 'validation_source':'128 checking E8.5 cells/type maximum; 256 checking E9.5 cells/type maximum. Source and target checks disjoint from all fitting cells.',
 'decoder':'Select five nearest E8.5 training donors to ORIGINAL neural forward target; random selection and legacy pre-correction as original. Share this frozen anchor for both arms; same bounded .1-regularized decoder.',
 'arms':{'original':1,'half_residual':.5},'selection':'No grid search, no type exclusions, no new candidate coefficient. Test only previously fixed lambda=.5.',
 'evaluation_representation':'Independent PCA30 fitted to <=1500 E9.5 checking cells only for scoring, never seen by network/donors/decoder. This imitates target-owned metric representation; not a fitting input.',
 'metrics':'RBF MMD² with five target-median bandwidth scales in scoring PCA30; target-covariance error; all-gene means; training-top500 mean changes; rank partial correlation controlling source gene expression; random20k all-gene pair variogram; separate training-HVG pair diagnostic. No official skill rescaling or frozen typing probe.',
 'gate':'Half-residual must lower macro MMD in >=4/5 folds and >=5% on average; mean covariance error >=5% lower; all-gene mean RMSE and all-gene variogram MSE at most2% worse; mean direction correlation at most .02 worse. Gate set before evaluation; report negative types.',
 'limitations':['Previously explored overlapping cell splits, not biological replicates or a never-seen holdout.','Forward observed-stage duration1 is not future continuation from E9.5.','Training-stage donor E8.5 support differs from future E9.5 support.','Equally weighted type-level diagnostics differ from official population metrics and inferred types.','Derived OT validation labels still use training stage distributions; only outer check cells are held out.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
ns={'np':np,'minimize':minimize,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
for file,names in [('fit_decoder_t1.py',['evaluate']),('fit_gaussian_transport_t1.py',['optimize'])]:
 tree=ast.parse((ROOT/'analysis/scripts'/file).read_text())
 for name in names:
  node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[node],type_ignores=[]),file,'exec'),ns)
optimize=ns['optimize'];X=[];labels=[]
for stage in ['E8.5','E9.5']:
 a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X.append(sp.csr_matrix(a.X));labels.append(a.obs['celltype'].astype(str).to_numpy());del a
shared=sorted(set(labels[0])&set(labels[1]));splits=np.load(SPLIT/'split_indices.npz');pcaaudit=json.loads((SPLIT/'pca_audit.json').read_text());start=time.monotonic();rows=[];fits=[];saved={};audit=[]
def mean(x):return np.asarray(x.mean(axis=0,dtype=np.float64)).ravel()
def variance(x):return mean(x.multiply(x))-mean(x)**2
def mmd(x,y,bw):
 xx=cdist(x,x,'sqeuclidean');yy=cdist(y,y,'sqeuclidean');xy=cdist(x,y,'sqeuclidean');scores=[]
 for scale in [.25,.5,1,2,4]:
  a=np.exp(-scale*xx/(2*bw));b=np.exp(-scale*yy/(2*bw));c=np.exp(-scale*xy/(2*bw));scores.append((a.sum()-len(x))/(len(x)*(len(x)-1))+(b.sum()-len(y))/(len(y)*(len(y)-1))-2*c.mean())
 return float(np.mean(scores))
def vario(x,pairs):
 return np.concatenate([np.sqrt(np.abs(x[:,pairs[i:i+500,0]]-x[:,pairs[i:i+500,1]])).mean(0) for i in range(0,len(pairs),500)])
def direction(p,t,ref):
 a=rankdata(p);b=rankdata(t);z=rankdata(ref);a=a-a.mean();b=b-b.mean();z=z-z.mean();a-=z*(a@z)/(z@z);b-=z*(b@z)/(z@z)
 return float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))
for fold in range(5):
 train=[splits[f'outer{fold}_stage{s}_train'] for s in range(2)];check=[splits[f'outer{fold}_stage{s}_check'] for s in range(2)];pf=SPLIT/f'outer{fold}_pca.npz';p=np.load(pf);V=p['components'].astype(float);ns['V']=V
 assert hashlib.sha256(pf.read_bytes()).hexdigest()==next(t['sha256'] for t in pcaaudit if t['tag']==f'outer{fold}')
 for s,key in enumerate(['early_indices','late_indices']):assert not len(np.intersect1d(train[s],check[s])) and not len(np.setdiff1d(p[key],train[s]))
 Z=[np.asarray(a@V.T) for a in X];pooled=np.concatenate([Z[s][train[s]] for s in range(2)]);center=pooled.mean(0);scale=np.maximum(pooled.std(0),.1);rng=np.random.default_rng(SEED+fold);features=[];targets=[];masks=[];caps={};pairs={}
 for k,c in enumerate(shared):
  idx=[train[s][labels[s][train[s]]==c] for s in range(2)];i0,i1=[np.sort(rng.choice(t,min(384,len(t)),replace=False)) for t in idx];E=Z[0][i0];L=Z[1][i1];C=cdist(E,L,'sqeuclidean');eps=.1*np.median(C[C>0]);K=-C/eps;u=np.zeros(len(E));v=np.zeros(len(L));err=np.inf
  for iteration in range(2000):
   u=-np.log(len(E))-logsumexp(K+v[None,:],axis=1);v=-np.log(len(L))-logsumexp(K+u[:,None],axis=0)
   if iteration%25==0:
    P=np.exp(K+u[:,None]+v[None,:]);err=max(np.max(abs(P.sum(1)-1/len(E))),np.max(abs(P.sum(0)-1/len(L))))
    if err<1e-6:break
  P=np.exp(K+u[:,None]+v[None,:]);assert err<1e-5;ancestor=P.T@E/P.sum(0)[:,None];velocity=L-ancestor;caps[c]=float(np.quantile(np.linalg.norm(velocity,axis=1),.95));valid=np.zeros(len(L),bool);valid[rng.choice(len(L),max(1,len(L)//5),replace=False)]=True
  times=np.column_stack([np.zeros(len(L)),rng.uniform(size=(len(L),2)),np.ones(len(L))]);points=ancestor[:,None,:]+times[:,:,None]*velocity[:,None,:];onehot=np.zeros((len(L)*4,len(shared)));onehot[:,k]=1
  features.append(np.concatenate([(points.reshape(-1,20)-center)/scale,onehot],axis=1).astype(np.float32));targets.append(np.repeat(velocity/scale,4,axis=0).astype(np.float32));masks.append(np.repeat(~valid,4));pairs[c]={'early_indices':i0,'late_indices':i1,'ancestor':ancestor,'velocity':velocity,'validation_anchor':valid,'ot_marginal_error':float(err)}
 F=np.concatenate(features);Y=np.concatenate(targets);mask=np.concatenate(masks);net=MLPRegressor(hidden_layer_sizes=(64,64),activation='tanh',solver='adam',alpha=.001,batch_size=256,learning_rate_init=.001,max_iter=1,random_state=SEED+fold,shuffle=True);best=np.inf;bestepoch=0;history=[]
 for epoch in range(120):
  net.partial_fit(F[mask],Y[mask]);loss=float(np.mean((net.predict(F[~mask])-Y[~mask])**2));history.append(loss)
  if loss<best-1e-6:best=loss;bestepoch=epoch+1;bestnet=copy.deepcopy(net)
  if epoch+1-bestepoch>=20:break
 net=bestnet;joblib.dump({'network':net,'center':center,'scale':scale,'caps':caps,'pairs':pairs,'types':shared,'pca_components':V},OUT/f'fold{fold}_neural_flow.joblib');fits.append({'fold':fold,'best_epoch':bestepoch,'inner_derived_label_losses':history,'zero_velocity_inner_loss':float(np.mean(Y[~mask]**2))})
 print('fold',fold,'network fitted epoch',bestepoch,'elapsed',round(time.monotonic()-start),flush=True)
 eval_rng=np.random.default_rng(SEED+fold+100);eval_idx=np.sort(eval_rng.choice(check[1],min(1500,len(check[1])),replace=False));assert not len(np.intersect1d(eval_idx,train[1]));evalpca=PCA(n_components=30,svd_solver='randomized',random_state=SEED+fold).fit(X[1][eval_idx].toarray());W=evalpca.components_.astype(float);np.savez_compressed(OUT/f'fold{fold}_evaluation_pca.npz',components=W,center=evalpca.mean_,target_indices=eval_idx)
 for k,c in enumerate(shared):
  rr=np.random.default_rng(SEED+fold*100+k+1000);tr=[train[s][labels[s][train[s]]==c] for s in range(2)];ck=[check[s][labels[s][check[s]]==c] for s in range(2)];ix=[np.sort(rr.choice(t,min(cap,len(t)),replace=False)) for t,cap in zip(ck,[128,256])]
  for s in range(2):assert not len(np.intersect1d(ix[s],train[s]));saved[f'f{fold}_t{k}_s{s}']=ix[s]
  origin=Z[0][ix[0]];pos=origin.copy();onehot=np.zeros((len(pos),len(shared)));onehot[:,k]=1
  for step in range(16):
   f=np.concatenate([(pos-center)/scale,onehot],axis=1).astype(np.float32);vel=net.predict(f)*scale;norm=np.linalg.norm(vel,axis=1);vel*=np.minimum(1,caps[c]/np.maximum(norm,1e-12))[:,None];pos+=1/16*vel
  delta=pos-origin;avg=delta.mean(0);goals={'original':pos,'half_residual':origin+avg+.5*(delta-avg)};assert np.allclose(goals['half_residual'].mean(0),pos.mean(0),atol=1e-10)
  dist=cdist(pos,Z[0][tr[0]],'sqeuclidean');near=np.argsort(dist,axis=1)[:,:min(5,len(tr[0]))];donors=[]
  for j,nb in enumerate(near):
   dd=dist[j,nb];temperature=max(float(np.median(dd)),1e-8);prob=np.exp(-(dd-dd.min())/temperature);prob/=prob.sum();donors.append(tr[0][rr.choice(nb,p=prob)])
  donors=np.asarray(donors);assert not len(np.intersect1d(donors,check[0]));raw=X[0][donors].toarray();residual=(pos-Z[0][donors])@V;gain=np.exp(np.clip(.5*residual/(raw+.25),-np.log(2),np.log(2)));anchor=(raw*gain).astype(float);linear=np.expm1(anchor);linear*=10000/linear.sum(1,keepdims=True);anchor=np.log1p(linear).astype(np.float32)
  source=X[0][ix[0]].toarray();truth=X[1][ix[1]].toarray();truthz=truth@W.T;tcov=np.cov(truthz,rowvar=False,bias=True);bw=max(float(np.median(pdist(truthz,'sqeuclidean'))),1e-8);tm=truth.mean(0,dtype=float);sm=source.mean(0,dtype=float);de=np.argsort(abs(mean(X[1][tr[1]])-mean(X[0][tr[0]])))[-500:]
  hv=np.argsort(variance(sp.vstack([X[s][tr[s]] for s in range(2)])))[-200:];allpairs=rr.integers(0,source.shape[1],size=(20000,2));allpairs=allpairs[allpairs[:,0]!=allpairs[:,1]];hp=rr.integers(0,200,size=(2000,2));hp=hv[hp[hp[:,0]!=hp[:,1]]];tv=vario(truth,allpairs);th=vario(truth,hp)
  saved[f'f{fold}_t{k}_donors']=donors;saved[f'f{fold}_t{k}_original_target']=pos;saved[f'f{fold}_t{k}_mean_motion']=avg
  for method,goal in goals.items():
   outputs=[optimize(a,t) for a,t in zip(anchor,goal)];pred=np.stack([x[0] for x in outputs]);assert np.isfinite(pred).all() and pred.min()>=0 and np.array_equal(pred>0,anchor>0);assert np.allclose(np.expm1(pred.astype(float)).sum(1),10000,rtol=1e-6)
   pm=pred.mean(0,dtype=float);zp=pred@W.T;v=vario(pred,allpairs);h=vario(pred,hp)
   rec={'fold':fold,'celltype':c,'method':method,'n_source':len(source),'n_target':len(truth),'gene_mean_rmse':float(np.sqrt(np.mean((pm-tm)**2))),
    'de500_shift_rmse':float(np.sqrt(np.mean((pm[de]-tm[de])**2))),'direction_partial_rank':direction(pm-sm,tm-sm,sm),
    'mmd2_eval_pca30':mmd(zp,truthz,bw),'eval_covariance_relative_error':float(np.linalg.norm(np.cov(zp,rowvar=False,bias=True)-tcov)/np.linalg.norm(tcov)),
    'all_gene_pair_variogram_mse':float(np.mean((v-tv)**2)),'hvg_pair_variogram_mse':float(np.mean((h-th)**2)),
    'detection_mae':float(np.abs((pred>0).mean(0)-(truth>0).mean(0)).mean()),'converged':sum(x[1] for x in outputs),'accepted':sum(x[2] for x in outputs)}
   rows.append(rec);audit.append({'fold':fold,'celltype':c,'method':method,'prediction_sha256':hashlib.sha256(pred.tobytes()).hexdigest()});saved[f'f{fold}_t{k}_{method}_gene_mean']=pm
  print('fold',fold,c,'decoded',round(time.monotonic()-start),flush=True)
 np.savez_compressed(OUT/'indices_targets_gene_means.npz',**saved);(OUT/'checkpoint.json').write_text(json.dumps({'completed_folds':fold+1,'rows':rows},indent=2)+'\n')
summary={method:{key:float(np.mean([x[key] for x in rows if x['method']==method])) for key in METRICS} for method in METHODS};byfold=[{'fold':fold,'method':method,**{key:float(np.mean([x[key] for x in rows if x['fold']==fold and x['method']==method])) for key in METRICS}} for fold in range(5) for method in METHODS]
a=summary['original'];b=summary['half_residual'];wins=sum(next(x['mmd2_eval_pca30'] for x in byfold if x['fold']==f and x['method']=='half_residual')<next(x['mmd2_eval_pca30'] for x in byfold if x['fold']==f and x['method']=='original') for f in range(5))
gates={'mmd_wins_at_least4':wins>=4,'mmd_average_5pct':b['mmd2_eval_pca30']<=.95*a['mmd2_eval_pca30'],'covariance_average_5pct':b['eval_covariance_relative_error']<=.95*a['eval_covariance_relative_error'],'mean_guard_2pct':b['gene_mean_rmse']<=1.02*a['gene_mean_rmse'],'variogram_guard_2pct':b['all_gene_pair_variogram_mse']<=1.02*a['all_gene_pair_variogram_mse'],'direction_guard_0_02':b['direction_partial_rank']>=a['direction_partial_rank']-.02}
inputs=[SPLIT/'split_indices.npz',ROOT/'analysis/scripts/fit_decoder_t1.py',ROOT/'analysis/scripts/fit_gaussian_transport_t1.py']+[SPLIT/f'outer{f}_pca.npz' for f in range(5)]+[ROOT/f'data/raw/T1/{s}_RNA.h5ad' for s in ['E8.5','E9.5']]
report={'plan':PLAN,'summary':summary,'by_fold':byfold,'rows':rows,'gates':gates,'gate_passed':all(gates.values()),'mmd_fold_wins':wins,'fit_audits':fits,'prediction_audit':audit,'elapsed_seconds':time.monotonic()-start,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','anndata','joblib']},'official_activity':'none'}
(OUT/'validation_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'summary':summary,'gates':gates,'gate_passed':report['gate_passed']},indent=2),flush=True)
