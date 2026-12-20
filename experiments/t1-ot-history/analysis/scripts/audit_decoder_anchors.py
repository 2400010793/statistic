"""Offline paired anchor audit with fixed Gaussian targets and decoder.
Three anchor arms separate inherited neural pre-correction from donor switching.
"""
from pathlib import Path
import ast,json,hashlib,platform,importlib.metadata
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
import anndata as ad
import joblib
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/anchor_round12';OUT.mkdir(parents=True,exist_ok=True)
FLOW=ROOT/'analysis/results/architecture_round4';SEED=20261116
PLAN={'seed':SEED,'round':12,'scope':'Offline diagnostic; no submission, format API or held-out truth.',
 'target_families':{'fixed':'gaussian_round9','adaptive':'gaussian_round10'},
 'arms':['legacy_neural_anchor','raw_E9_donor','raw_E9_source'],
 'fixed':['source indices and order','cell composition','PCA20','each Gaussian future target','decoder loss and solver'],
 'comparison':'Legacy -> raw donor removes the inherited neural expression pre-correction, preserving donor identity and zeros. Raw donor -> source changes donor identity and support, with no neural pre-correction in either.',
 'decoder':'Same .1 expression trust penalty and bounded log-count tilt; optimize each unique source once, no parameter search.',
 'diagnostics':['target residual and direction','change from chosen anchor','change from original source','support differences','top200 gene correlation change','sampled gene-pair variogram change','expression change outside the predicted PCA20 subspace'],
 'interpretation':'Smaller distance to an anchor or smaller distribution change does not establish better future prediction. Different anchors can introduce a conservative bias.',
 'limitations':['These future targets are unvalidated predictions.','Frozen positive support may miss true activations.','Fixed and adaptive targets are separate paired comparisons; target residuals are not comparable accuracy measures across targets.','No new-seed official replication or population-size change.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
ns={'np':np,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
tree=ast.parse((ROOT/'analysis/scripts/fit_decoder_t1.py').read_text())
for name in ['evaluate','summary','geometry']:
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'pure_decoder','exec'),ns)
evaluate=ns['evaluate'];geometry=ns['geometry']
model=joblib.load(FLOW/'fitted_neural_flow.joblib');V=model['pca_components']
gen=np.load(FLOW/'generation_parameters.npz');src=gen['uniform_source_indices'];lookup=np.searchsorted(gen['union_source_indices'],src);donor=gen['donor_indices'][lookup]
late=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad');S=sp.csr_matrix(late.X)
source=S[src].toarray();rawdonor=S[donor].toarray();labels=late.obs['celltype'].astype(str).to_numpy()
assert np.array_equal(labels[src],labels[donor])
mask=np.isin(labels[src],model['types']);outlabels=labels[src]
legacy=ad.read_h5ad(FLOW/'neural_ot_E10.5.h5ad');assert legacy.var_names.equals(late.var_names)
legacyX=np.asarray(legacy.X);assert np.array_equal(legacyX>0,rawdonor>0)
assert np.array_equal(legacyX[~mask],source[~mask]);assert np.array_equal(rawdonor[~mask],source[~mask])
del late,S
original=source@V.T
features=np.argsort(source.var(0))[-200:];basecorr=np.corrcoef(source[:,features],rowvar=False)
rng=np.random.default_rng(SEED);gpairs=rng.integers(0,source.shape[1],size=(20000,2));gpairs=gpairs[gpairs[:,0]!=gpairs[:,1]]
def variogram(X):
 parts=[]
 for start in range(0,len(gpairs),500):
  p=gpairs[start:start+500];parts.append(np.sqrt(np.abs(X[:,p[:,0]]-X[:,p[:,1]])).mean(0))
 return np.concatenate(parts)
basevario=variogram(source)
unique,first,inverse=np.unique(src,return_index=True,return_inverse=True)
results={};files={};models={};optimizations={};bytype={}
for family,folder in PLAN['target_families'].items():
 target_file=ROOT/'analysis/results'/folder/'forecast_parameters.npz';par=np.load(target_file)
 assert np.array_equal(src,par['source_indices']) and np.array_equal(donor,par['donor_indices'])
 target=par['future_latent'];results[family]={};bytype[family]={}
 ref_name='gaussian_ot_decode' if family=='fixed' else 'adaptive_gaussian_decode'
 reference=ad.read_h5ad(ROOT/'analysis/results'/folder/f'{ref_name}_E10.5.h5ad')
 for arm,anchor in [('legacy_neural_anchor',legacyX),('raw_E9_donor',rawdonor),('raw_E9_source',source)]:
  values=anchor.copy();coefficients=np.zeros((len(unique),20));rows=[];bound_fracs=[]
  for j,r in enumerate(first):
   if not mask[r]:continue
   pos=anchor[r]>0;W=np.ascontiguousarray(V[:,pos]);x0=anchor[r,pos].astype(float)
   initial=np.linalg.norm(W@x0-target[r]);initial_loss=.5*initial**2
   if initial<1e-10:continue
   def fun(t):
    f,g,_,_=evaluate(t,W,x0,target[r]);return f,g
   fit=minimize(fun,np.zeros(20),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-10,'gtol':1e-6,'maxls':30})
   _,_,candidate,gain=evaluate(fit.x,W,x0,target[r]);candidate=candidate.astype(np.float32)
   residual=W@candidate-target[r];dx=candidate.astype(float)-x0
   loss=.5*(residual@residual+.1*(dx@dx))
   accepted=bool(np.isfinite(candidate).all() and candidate.min()>0 and loss<initial_loss and np.linalg.norm(residual)<initial)
   if accepted:
    coefficients[j]=fit.x
    for rr in np.flatnonzero(inverse==j):values[rr,pos]=candidate
   rows.append({'source':int(src[r]),'accepted':accepted,'converged':bool(fit.success),'iterations':int(fit.nit)})
   bound_fracs.append(float(np.mean(np.abs(gain)>.95*np.log(2))))
  assert np.array_equal(values>0,anchor>0) and np.array_equal(values[~mask],source[~mask])
  assert np.isfinite(values).all() and values.min()>=0
  sums=np.expm1(values.astype(float)).sum(1);assert np.allclose(sums,10000,rtol=1e-6)
  coords=values@V.T;g,err,cosine=geometry(coords,original,target,mask)
  diff=values.astype(float)-source
  total_energy=np.sum(diff*diff,axis=1);projected_energy=np.sum((diff@V.T)**2,axis=1)
  orthogonal=np.maximum(0,total_energy-projected_energy)
  initial_err=np.linalg.norm(anchor@V.T-target,axis=1)
  rec={'geometry':g,'mean_initial_target_distance':float(initial_err[mask].mean()),
   'mean_L2_change_from_anchor_shared':float(np.linalg.norm(values[mask]-anchor[mask],axis=1).mean()),
   'mean_L2_change_from_source_shared':float(np.sqrt(total_energy[mask]).mean()),
   'mean_abs_change_from_source_all':float(np.abs(diff).mean()),
   'mean_orthogonal_change_norm_shared':float(np.sqrt(orthogonal[mask]).mean()),
   'orthogonal_fraction_squared_change_shared':float(orthogonal[mask].sum()/max(total_energy[mask].sum(),1e-12)),
   'changed_zero_positions_vs_source':int(np.sum((values>0)!=(source>0))),
   'zero_fraction':float(np.mean(values==0)),
   'top200_correlation_relative_change_vs_source':float(np.linalg.norm(np.corrcoef(values[:,features],rowvar=False)-basecorr)/np.linalg.norm(basecorr)),
   'variogram_MSE_vs_source_NOT_target_error':float(np.mean((variogram(values)-basevario)**2)),
   'mean_near_bound_positive_fraction':float(np.mean(bound_fracs)),
   'converged':sum(x['converged'] for x in rows),'accepted':sum(x['accepted'] for x in rows),
   'n_unique_shared':len(rows),'inverse_log_sum_min_max':[float(sums.min()),float(sums.max())]}
  if arm=='legacy_neural_anchor':
   rec['max_reproduction_difference']=float(np.max(np.abs(values-reference.X)))
   assert rec['max_reproduction_difference']<2e-6
  else:
   name=f'gaussian_{family}_{"donor" if arm=="raw_E9_donor" else "source"}'
   dest=OUT/f'{name}_E10.5.h5ad';a=ad.AnnData(X=values,obs=legacy.obs.copy(),var=legacy.var.copy());a.write_h5ad(dest,compression='gzip',compression_opts=1)
   check=ad.read_h5ad(dest);assert np.array_equal(check.X,values) and check.var_names.equals(legacy.var_names) and not len(check.obs.columns)
   files[name]={'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}
   models[name]={'architecture':f'Frozen {family} Gaussian target with {arm} anchor; unchanged constrained decoder'}
   np.savez_compressed(OUT/f'{name}_parameters.npz',source_indices=src,anchor_indices=donor if arm=='raw_E9_donor' else src,unique_source_indices=unique,coefficients=coefficients,future_latent=target)
   del check,a
  results[family][arm]=rec;optimizations[f'{family}/{arm}']=rows
  bytype[family][arm]=[{'celltype':c,'n':int(np.sum(outlabels==c)),
    'mean_target_error':float(err[outlabels==c].mean()),'mean_change_from_source':float(np.sqrt(total_energy[outlabels==c]).mean()),
    'median_direction_cosine':float(np.median(cosine[outlabels==c]))} for c in model['types']]
  print(family,arm,'target error',rec['geometry']['decoder_error_norm']['mean'],'change',rec['mean_L2_change_from_source_shared'],'orthogonal',rec['mean_orthogonal_change_norm_shared'],flush=True)
  del values,diff
 del reference
inputs=[FLOW/'fitted_neural_flow.joblib',FLOW/'generation_parameters.npz',FLOW/'neural_ot_E10.5.h5ad',ROOT/'data/raw/T1/E9.5_RNA.h5ad',ROOT/'analysis/scripts/fit_decoder_t1.py']
for folder in PLAN['target_families'].values():inputs.append(ROOT/'analysis/results'/folder/'forecast_parameters.npz')
manifest={**PLAN,'models':models,'files':files,'diagnostics':results,'by_type':bytype,
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
 'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','anndata','joblib']},'official_evaluation':'not_submitted; no API requests'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(OUT/'optimization_audit.json').write_text(json.dumps(optimizations,indent=2)+'\n')
print('Finished all paired anchor comparisons',flush=True)
