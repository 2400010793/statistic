"""Replicated residual gene directions with nested training-only reliability."""
from pathlib import Path
import json,hashlib
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
from residual_axis_core import extend_target,decode,evaluate
from consensus_residual_axis_core import fit_consensus_axis
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/crosslabel_consensus_round21';PREV=ROOT/'analysis/results/crosslabel_audit_round18';NAME='neural_crosslabel_consensus_axis';OUT.mkdir(parents=True,exist_ok=True)
PLAN={'seed':20261130,'scope':'Post-P2 exploratory candidate; uses only released stages and saved parameters; no API.',
 'hypothesis':'Global PCA20 misses much of the observed cross-label mean expression change. A type-specific orthogonal residual axis may improve full-gene directions without replacing the learned latent flow.',
 'estimation':'Within EACH fitting partition, use4 complementary random early/late half splits, recompute neighbor weights and raw residual historical means outside PCA. Per gene signal=max(mean(rA*rB),0); full-mean noise=mean((rA-rB)^2)/4; reliability=signal/(signal+noise). Multiply full-data raw residual by reliability and use reliability-weighted nullspace projection to remove PCA overlap while keeping rejected genes zero. Seeds and4 repetitions fixed; no held-out probe or opposite outer fit enters reliability.',
 'forecast':'Keep20-dimensional targets exactly. Add coordinate source@axis+.25*||r||, using the existing fixed .25 horizon, with zero residual falling back to original20-dimensional decoder.',
 'decoder':'Same bounded log-count-tilt, exact10000 row normalization, source positive support and .1 expression trust loss. Extend from20 to21 dimensions; no post-hoc second decode.',
 'fixed':['source2000 cells and composition','four group gates and362 selected rows','all existing20-dimensional targets','original best1638 unselected rows','positive support','horizon.25','regularization.1 and gain bounds','no coefficient grid'],
 'checks':['20-dimensional control must bitwise reproduce scored candidate','finite difference gradient for21 dimensions','zero-motion identity','opposite-half historical-direction checks and same-time noise controls'],
 'limits':['Repeated inner splits overlap; reliability is not a calibrated probability.','Historical subtype identity differences may not persist as future temporal changes.','Small aggregate official score changes cannot locate erroneous types or genes.','PCA and group selection are shared exploratory inputs.','Fixed positive support still misses new gene activation.','A rank-one extension cannot recover arbitrary residual covariance.','Independent cell error estimates understate biological replicate uncertainty.','Weighted plug-in variance treats learned matching weights as fixed and does not model their selection uncertainty.']}
(OUT/'candidate_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
V=joblib.load(ROOT/'analysis/results/architecture_round4/fitted_neural_flow.joblib')['pca_components'];experts=joblib.load(PREV/'corrected_experts.joblib');par=np.load(PREV/'forecast_parameters.npz');src=par['source_indices'];selected=par['selected'];target=par['future_latent'];X=[];Z=[];labels=[]
for stage in ['E8.5','E9.5']:
 a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X.append(sp.csr_matrix(a.X));Z.append(np.asarray(X[-1]@V.T));labels.append(a.obs['celltype'].astype(str).to_numpy())
source=X[1][src].toarray();old=ad.read_h5ad(PREV/'neural_crosslabel_debiased_E10.5.h5ad');base=ad.read_h5ad(ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad');values=base.X.copy();fits={};rows=[];optim=[];control_error=0.;gradient_error=None
unique,first,inverse=np.unique(src,return_index=True,return_inverse=True)
for ci,(c,e) in enumerate(experts.items()):
 fit=fit_consensus_axis(X[0],X[1],Z[0],Z[1],np.arange(X[0].shape[0]),np.flatnonzero(labels[1]==c),V,labels[0],e['early_pool_type'],seed=20261130+ci);fits[c]=fit;ix=np.flatnonzero(selected&(labels[1][src]==c));basis,goals=extend_target(source[ix],target[ix],V,fit);assert np.max(abs(V@fit['axis']))<1e-9
 if gradient_error is None:
  a=source[ix[0]];p=a>0;theta=np.linspace(-.1,.1,len(basis));f,g,_=evaluate(theta,basis[:,p],a[p].astype(float),goals[0]);fd=[]
  for j in range(len(basis)):
   step=np.zeros(len(basis));step[j]=1e-5;fd.append((evaluate(theta+step,basis[:,p],a[p].astype(float),goals[0])[0]-evaluate(theta-step,basis[:,p],a[p].astype(float),goals[0])[0])/(2e-5))
  gradient_error=float(np.max(abs(np.array(fd)-g)));assert np.allclose(fd,g,rtol=2e-4,atol=2e-6)
  identity=decode(a,basis@a.astype(float),basis)[0];assert np.array_equal(identity,a)
 goal_lookup={r:goals[j] for j,r in enumerate(ix)}
 for j,r in enumerate(first):
  if r not in goal_lookup:continue
  control,_,_,_=decode(source[r],target[r],V);control_error=max(control_error,float(np.max(abs(control-old.X[r]))));out,conv,accepted,niter=decode(source[r],goal_lookup[r],basis);values[inverse==j]=out;optim.append({'source_index':int(src[r]),'late_type':c,'converged':conv,'accepted':accepted,'iterations':niter})
 oldchange=(old.X[ix].astype(float)-source[ix]).mean(0);newchange=(values[ix].astype(float)-source[ix]).mean(0);d=fit['history'];cos=lambda u,v:float(u@v/max(np.linalg.norm(u)*np.linalg.norm(v),1e-20));top=np.argsort(abs(d))[-500:]
 rows.append({'late_type':c,'n_output':len(ix),'effective_early_n':fit['effective_early_n'],'n_mean_late':fit['n_late'],'prior_variance':fit['prior_variance'],'residual_length':fit['length'],'raw_history_length':float(np.linalg.norm(d)),'shrunk_history_length':float(np.linalg.norm(fit['shrunken_history'])),'mean_reliability':float(fit['reliability'].mean()),'reliable_gene_count':int((fit['reliability']>0).sum()),'retained_raw_residual_energy':float(np.sum(fit['residual']**2)/np.sum(fit['raw_residual']**2)),'old_history_direction_cosine':cos(oldchange,d),'new_history_direction_cosine':cos(newchange,d),'old_top500_sign_agreement':float(np.mean(oldchange[top]*d[top]>0)),'new_top500_sign_agreement':float(np.mean(newchange[top]*d[top]>0)),'old_latent_residual':float(np.linalg.norm(old.X[ix]@V.T-target[ix],axis=1).mean()),'new_latent_residual':float(np.linalg.norm(values[ix]@V.T-target[ix],axis=1).mean()),'new_axis_residual':float(np.abs(values[ix]@fit['axis']-goals[:,-1]).mean()),'old_mean_gene_movement':float(np.linalg.norm(oldchange)),'new_mean_gene_movement':float(np.linalg.norm(newchange))});print(json.dumps(rows[-1]),flush=True)
assert control_error==0;assert np.array_equal(values[~selected],base.X[~selected]);assert np.array_equal(values>0,base.X>0);assert np.isfinite(values).all() and values.min()>=0;assert np.allclose(np.expm1(values.astype(float)).sum(1),10000,rtol=1e-6)
dest=OUT/f'{NAME}_E10.5.h5ad';a=ad.AnnData(X=values,obs=base.obs.copy(),var=base.var.copy());a.write_h5ad(dest,compression='gzip',compression_opts=1);check=ad.read_h5ad(dest);assert np.array_equal(check.X,values) and check.var_names.equals(base.var_names)
joblib.dump(fits,OUT/'residual_axis_fits.joblib',compress=3);np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,selected=selected,future_latent=target)
inputs=[PREV/'corrected_experts.joblib',PREV/'forecast_parameters.npz',PREV/'neural_crosslabel_debiased_E10.5.h5ad',ROOT/'analysis/results/architecture_round4/fitted_neural_flow.joblib',ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad',ROOT/'analysis/scripts/residual_axis_core.py',ROOT/'analysis/scripts/pooled_residual_axis_core.py',ROOT/'analysis/scripts/consensus_residual_axis_core.py']+[ROOT/f'data/raw/T1/{stage}_RNA.h5ad' for stage in ['E8.5','E9.5']]
m={**PLAN,'models':{NAME:{'architecture':'Frozen best1638 rows plus existing362 cross-label experts extended with training-only complementary-half consensus residual gene axes;21-dimensional constrained decoding'}},'files':{NAME:{'path':str(dest),'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}},'diagnostics':{'control_replay_max_error':control_error,'gradient_max_error':gradient_error,'n_unique_optimized':len(optim),'converged':sum(r['converged'] for r in optim),'accepted':sum(r['accepted'] for r in optim),'unselected_rows_unchanged':True},'by_type':rows,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'official_evaluation':'not_submitted; no API requests'}
(OUT/'run_manifest.json').write_text(json.dumps(m,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optim,indent=2)+'\n')
