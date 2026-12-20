"""Strict outer and inner train-only PCA for observed-stage moment validation.

This does not generate E10.5 predictions or call any competition API.
"""
from pathlib import Path
import ast,hashlib,json,time,platform,importlib.metadata
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
import anndata as ad
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/validation_round11';OUT.mkdir(parents=True,exist_ok=True)
SEED=20261118;GRID=np.array([0.,.25,.5,.75,1.]);N_OUTER=5;N_INNER=3
PLAN={'seed':SEED,'purpose':'Test whether adaptive Gaussian covariance mapping still helps when PCA is refitted inside both outer and inner training partitions.',
 'scope':'Observed E8.5 to E9.5 moment transfer only; no forecast generation, decoding or API calls.',
 'outer_splits':N_OUTER,'inner_splits':N_INNER,'split':'Stratified half split within each observed stage and cell type; the same partitions are used by both representation arms.',
 'features':'All original 32285 genes, original log1p values; no data-dependent gene selection or gene scaling.',
 'PCA':'20 centered randomized PCs, 1500 fitting cells per stage; refit in each strict outer fold and each strict inner fold. n_iter=auto, sklearn defaults.',
 'arms':['shared_PCA_exploratory_comparator','strict_train_only_PCA'],
 'beta_grid':GRID.tolist(),'selection':'Minimize mean relative covariance error over three inner checking halves; exact ties choose lower beta. Outer checking cells cannot enter PCA, moment fitting or beta selection.',
 'mean':'Center deformation on the available source checking batch mean; never use target checking moments in predictions.',
 'primary_comparison':'Within strict arm, adaptive vs full Gaussian and mean-only on the same outer checking cells.',
 'limitations':['No independent third developmental timepoint.','This validates representation and moment-selection pipeline, not the old neural decoder or full future generator.',
 'Types, gene panel and method family were chosen in earlier exploratory work; these cells are not a never-before-inspected final holdout.',
 'Repeated splits overlap and cells lack embryo/batch identifiers; no biological-replicate significance claims.',
 'Different PCA arms use different coordinate systems; absolute errors across arms are descriptive, not a pure isolated leakage-effect estimate.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
ns={'np':np,'LedoitWolf':LedoitWolf}
tree=ast.parse((ROOT/'analysis/scripts/fit_adaptive_gaussian_t1.py').read_text())
for name in ['root_spd','fit_map','covariance']:
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'gaussian_pure_function','exec'),ns)
fit_map=ns['fit_map'];covariance=ns['covariance']
X=[];labels=[];genes=None
for stage in ['E8.5','E9.5']:
 a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad')
 if genes is None:genes=a.var_names.to_numpy()
 else:assert np.array_equal(genes,a.var_names.to_numpy())
 X.append(sp.csr_matrix(a.X));labels.append(a.obs['celltype'].astype(str).to_numpy());del a
shared=sorted(set(labels[0])&set(labels[1]));allids=[np.arange(a.shape[0]) for a in X]
old=np.load(ROOT/'analysis/results/update_round2/fit_parameters.npz')
oldV=old['components'].astype(float);oldcenter=old['center'].astype(float)
oldz=[np.asarray(a@oldV.T)-oldcenter@oldV.T for a in X]
records=[];split_records={};pca_records=[];selection_records=[];started=time.monotonic()

def split(pools,seed):
 rng=np.random.default_rng(seed);train=[];check=[]
 for stage in range(2):
  a=[];b=[]
  for c in sorted(np.unique(labels[stage][pools[stage]])):
   idx=pools[stage][labels[stage][pools[stage]]==c];idx=rng.permutation(idx);h=len(idx)//2
   a.extend(idx[:h]);b.extend(idx[h:])
  a=np.sort(np.array(a,dtype=int));b=np.sort(np.array(b,dtype=int))
  assert len(np.intersect1d(a,b))==0 and np.array_equal(np.sort(np.r_[a,b]),np.sort(pools[stage]))
  train.append(a);check.append(b)
 return train,check

def fit_pca(pools,forbidden,seed,tag):
 rng=np.random.default_rng(seed)
 sample=[np.sort(rng.choice(pool,min(1500,len(pool)),replace=False)) for pool in pools]
 for stage in range(2):
  assert not len(np.setdiff1d(sample[stage],pools[stage]))
  assert not len(np.intersect1d(sample[stage],forbidden[stage]))
 dense=np.concatenate([X[s][sample[s]].toarray() for s in range(2)])
 pca=PCA(n_components=20,svd_solver='randomized',random_state=seed).fit(dense);del dense
 V=pca.components_.astype(float);center=pca.mean_.astype(float)
 assert np.allclose(V@V.T,np.eye(20),atol=1e-5)
 file=OUT/f'{tag}_pca.npz'
 np.savez_compressed(file,components=pca.components_,center=pca.mean_,early_indices=sample[0],late_indices=sample[1])
 pca_records.append({'tag':tag,'seed':seed,'training_pool_sizes':[len(p) for p in pools],
  'sample_sizes':[len(p) for p in sample],'explained_variance_ratio':float(pca.explained_variance_ratio_.sum()),
  'no_forbidden_cells':True,'file':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
 z=[np.asarray(a@V.T)-center@V.T for a in X]
 print(tag,'PCA complete',round(time.monotonic()-started,1),'seconds',flush=True)
 return z

def subsets(z,pools,c):return [z[s][pools[s][labels[s][pools[s]]==c]] for s in range(2)]

def losses(z,train,check,c):
 E,L=subsets(z,train,c);et,lt=subsets(z,check,c)
 _,_,_,_,A,_,_,_=fit_map(E,L)
 C=covariance(et);D=covariance(lt)
 result=[]
 for beta in GRID:
  T=np.eye(20)+beta*(A-np.eye(20));result.append(float(np.linalg.norm(T@C@T.T-D)/np.linalg.norm(D)))
 return result

for outer in range(N_OUTER):
 train,check=split(allids,SEED+100*outer)
 for s in range(2):
  split_records[f'outer{outer}_stage{s}_train']=train[s];split_records[f'outer{outer}_stage{s}_check']=check[s]
 strictz=fit_pca(train,check,SEED+100*outer+1,f'outer{outer}')
 inner_losses={arm:{c:[] for c in shared} for arm in ['shared','strict']}
 for inner in range(N_INNER):
  it,ic=split(train,SEED+100*outer+10+inner)
  for s in range(2):
   assert not len(np.intersect1d(it[s],check[s])) and not len(np.intersect1d(ic[s],check[s]))
   split_records[f'outer{outer}_inner{inner}_stage{s}_train']=it[s]
   split_records[f'outer{outer}_inner{inner}_stage{s}_check']=ic[s]
  innerz=fit_pca(it,[np.r_[ic[s],check[s]] for s in range(2)],SEED+100*outer+30+inner,f'outer{outer}_inner{inner}')
  for c in shared:
   inner_losses['strict'][c].append(losses(innerz,it,ic,c))
   inner_losses['shared'][c].append(losses(oldz,it,ic,c))
  del innerz
 for arm,z in [('shared',oldz),('strict',strictz)]:
  for c in shared:
   lm=np.mean(inner_losses[arm][c],axis=0);beta=float(GRID[np.argmin(lm)])
   selection_records.append({'outer':outer,'arm':arm,'celltype':c,'selected_beta':beta,'inner_errors':inner_losses[arm][c],'mean_inner_errors':lm.tolist()})
   E,L=subsets(z,train,c);et,lt=subsets(z,check,c)
   a,b,_,_,A,_,_,_=fit_map(E,L);T=np.eye(20)+beta*(A-np.eye(20))
   predictions={'mean_only':et+b-a,'fixed_gaussian':b+(et-a)@A.T,
    'centered_gaussian':et+b-a+(et-et.mean(0))@(A-np.eye(20)).T,
    'adaptive_gaussian':et+b-a+(et-et.mean(0))@(T-np.eye(20)).T}
   assert np.allclose(predictions['adaptive_gaussian'].mean(0),predictions['mean_only'].mean(0),atol=1e-10)
   for method,pred in predictions.items():
    records.append({'outer':outer,'arm':arm,'celltype':c,'method':method,'selected_beta':beta,
     'mean_error':float(np.linalg.norm(pred.mean(0)-lt.mean(0))),
     'covariance_relative_error':float(np.linalg.norm(covariance(pred)-covariance(lt))/np.linalg.norm(covariance(lt))),
     'n_check_early':len(et),'n_check_late':len(lt)})
 del strictz
 np.savez_compressed(OUT/'split_indices.npz',**split_records)
 (OUT/'checkpoint.json').write_text(json.dumps({'completed_outer_folds':outer+1,'rows':records},indent=2)+'\n')
 print('OUTER',outer,'complete; elapsed',round(time.monotonic()-started,1),flush=True)

(OUT/'selection_audit.json').write_text(json.dumps(selection_records,indent=2)+'\n')
(OUT/'pca_audit.json').write_text(json.dumps(pca_records,indent=2)+'\n')
summary={}
for arm in ['shared','strict']:
 summary[arm]={method:{metric:float(np.mean([r[metric] for r in records if r['arm']==arm and r['method']==method])) for metric in ['mean_error','covariance_relative_error']} for method in ['mean_only','fixed_gaussian','centered_gaussian','adaptive_gaussian']}
report={'scope':PLAN,'summary':summary,'rows':records,'elapsed_seconds':time.monotonic()-started,
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'inputs_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'data/raw/T1/E8.5_RNA.h5ad',ROOT/'data/raw/T1/E9.5_RNA.h5ad',ROOT/'analysis/scripts/fit_adaptive_gaussian_t1.py',ROOT/'analysis/results/update_round2/fit_parameters.npz']},
 'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','anndata']},
 'integrity':{'outer_and_inner_disjoint_assertions_passed':True,'pca_fits':len(pca_records),'all_strict_pca_samples_inside_fitting_partition':True},
 'official_activity':'none'}
(OUT/'validation_results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
