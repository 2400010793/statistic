"""Local joint-family flow prototype; preserve the official best outside362 rows."""
from pathlib import Path
import json,hashlib
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
from boundary_family_core import fit_boundary_family
from crosslabel_core import forecast
from residual_axis_core import decode
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/joint_boundary_round25';PREV=ROOT/'analysis/results/crosslabel_audit_round18';NAME='neural_joint_boundary';SEED=20261205;OUT.mkdir(parents=True,exist_ok=True)
PLAN={'seed':SEED,'scope':'Local prototype addressing the observed annotation-coarsening failure; no API or future labels.',
 'families':{'Endothelium':['BEC','Endocardium'],'Foregut':['Epithelium','Hepatocyte','Foregut']},
 'architecture':'For each hypothesized family transport the expression-compatible portion of the early parent pool jointly to the compatible portion of all late branches. Weight each early cell by its fraction of30 neighbors in the late family among ALL late cells; weight each late cell by its fraction of30 neighbors in the early parent among ALL early cells. Zero-supported cells excluded, positive weights normalized; no new hard threshold. Use a self-transport reference over the same late family and same marginal weights. Fit branch RBF heads on the corrected joint velocity. Replace only the previously selected362 output rows using the existing20D decoder.',
 'fixed':['source sample2000 and composition','previous four-type and per-cell selection gates','original-best1638 unselected rows','PCA20','horizon.25 and4steps','RBF ridge.1','speed cap95percentile','decoder.1 and log-gain boundln2','source positive support'],
 'sampling':'Sample at most512 early and256 late per branch among positive-support cells, then reweight by compatibility, preserving estimated compatible late branch masses. Coupling epsilon=.1 median squared cross distance; cross and self use identical epsilon.',
 'changes_from_scored':'Joint rather than independent branch couplings; full parent pool instead of branch-neighbor-resampled early pool; matched whole-family self reference and marginals. These form a single mapping redesign; no single-component causal attribution.',
 'selection':'No hyperparameter grid. Full-gene residual axes from rounds19-22 are not combined with this prototype.',
 'limits':['Family groupings are expression-based hypotheses, not proven lineage.','Compatibility weights estimate expression overlap, not real fate probabilities.','Boundary weighting addresses the closed-family assumption but changes the estimand to an overlapping subpopulation.','Relative branch population change from E8.5 toE9.5 is not a fate-tracing measurement.','Self-control improvement does not imply future accuracy.','PCA20 still misses full-gene changes and fixed support misses new activation.','Only two time points do not identify continuation or saturation.']}
(OUT/'candidate_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n');V=joblib.load(ROOT/'analysis/results/architecture_round4/fitted_neural_flow.joblib')['pca_components'];X=[];Z=[];labels=[]
for stage in ['E8.5','E9.5']:
 a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X.append(sp.csr_matrix(a.X));Z.append(np.asarray(X[-1]@V.T));labels.append(a.obs['celltype'].astype(str).to_numpy())
par=np.load(PREV/'forecast_parameters.npz');src=par['source_indices'];selected=par['selected'];target=par['future_latent'].copy();source=X[1][src].toarray();outlabels=labels[1][src];old=ad.read_h5ad(PREV/'neural_crosslabel_debiased_E10.5.h5ad');base=ad.read_h5ad(ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad');values=base.X.copy();fits={};rows=[];optim=[];replay=0.;unique,first,inverse=np.unique(src,return_index=True,return_inverse=True)
for fi,(parent,children) in enumerate(PLAN['families'].items()):
 early=np.flatnonzero(labels[0]==parent);late=np.flatnonzero(np.isin(labels[1],children));family=fit_boundary_family(Z[0],Z[1],early,late,labels[0],labels[1],parent,children,SEED+fi,np.arange(len(Z[0])),np.arange(len(Z[1])));fits[parent]=family
 for c in children:
  ix=np.flatnonzero(selected&(outlabels==c))
  if not len(ix):continue
  e=family['heads'][c];target[ix],_=forecast(Z[1][src[ix]],e['anchors'],e['gram'],e['kernel_bandwidth_squared'],e['cap'],e['corrected_mean'],e['corrected_coef'])
  for j,r in enumerate(first):
   if not (selected[r] and outlabels[r]==c):continue
   control,_,_,_=decode(source[r],par['future_latent'][r],V);replay=max(replay,float(np.max(abs(control-old.X[r]))));values[inverse==j],conv,accepted,niter=decode(source[r],target[r],V);optim.append({'source_index':int(src[r]),'type':c,'converged':conv,'accepted':accepted,'iterations':niter})
  orig=Z[1][src[ix]];newz=values[ix]@V.T;oldz=old.X[ix]@V.T;rows.append({'late_type':c,'n_output':len(ix),'family':parent,'early_anchor_n':len(family['early_indices']),'family_late_anchor_n':len(family['late_indices']),'head_late_anchor_n':len(e['anchors']),'old_mean_cell_gene_motion':float(np.linalg.norm(old.X[ix].astype(float)-source[ix],axis=1).mean()),'new_mean_cell_gene_motion':float(np.linalg.norm(values[ix].astype(float)-source[ix],axis=1).mean()),'old_mean_gene_motion':float(np.linalg.norm((old.X[ix].astype(float)-source[ix]).mean(0))),'new_mean_gene_motion':float(np.linalg.norm((values[ix].astype(float)-source[ix]).mean(0))),'old_latent_variance_ratio':float(np.var(oldz,axis=0).sum()/np.var(orig,axis=0).sum()),'new_latent_variance_ratio':float(np.var(newz,axis=0).sum()/np.var(orig,axis=0).sum()),'decoder_target_residual':float(np.linalg.norm(newz-target[ix],axis=1).mean())});print(json.dumps(rows[-1]),flush=True)
assert replay==0;assert np.array_equal(values[~selected],base.X[~selected]);assert np.array_equal(values>0,base.X>0);assert np.isfinite(values).all() and values.min()>=0;assert np.allclose(np.expm1(values.astype(float)).sum(1),10000,rtol=1e-6)
dest=OUT/f'{NAME}_E10.5.h5ad';a=ad.AnnData(X=values,obs=base.obs.copy(),var=base.var.copy());a.write_h5ad(dest,compression='gzip',compression_opts=1);check=ad.read_h5ad(dest);assert np.array_equal(check.X,values) and check.var_names.equals(base.var_names)
joblib.dump(fits,OUT/'joint_family_fits.joblib',compress=3);np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,selected=selected,future_latent=target)
inputs=[PREV/'forecast_parameters.npz',PREV/'neural_crosslabel_debiased_E10.5.h5ad',ROOT/'analysis/results/architecture_round4/fitted_neural_flow.joblib',ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad']+[ROOT/'analysis/scripts'/s for s in ['boundary_family_core.py','crosslabel_core.py','residual_axis_core.py']]+[ROOT/f'data/raw/T1/{s}_RNA.h5ad' for s in ['E8.5','E9.5']]
manifest={**PLAN,'models':{NAME:{'architecture':PLAN['architecture']}},'files':{NAME:{'path':str(dest),'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}},'diagnostics':{'control_replay_max_error':replay,'n_unique_optimized':len(optim),'converged':sum(r['converged'] for r in optim),'accepted':sum(r['accepted'] for r in optim),'unselected_rows_unchanged':True},'by_type':rows,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'official_evaluation':'not_submitted; no API requests'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optim,indent=2)+'\n')
