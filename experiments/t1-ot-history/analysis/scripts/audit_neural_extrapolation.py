"""Read-only model/data audit of the scored best neural forecast. No retraining or API."""
from pathlib import Path
import hashlib,json,time,platform,importlib.metadata
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
import anndata as ad
import joblib
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/neural_audit_round14';OUT.mkdir(parents=True,exist_ok=True)
FLOW=ROOT/'analysis/results/architecture_round4';BEST=ROOT/'analysis/results/decoder_round6';SEED=20261120
PLAN={'seed':SEED,'scope':'Diagnostic audit of existing best scored model; frozen network, targets, donors, source indices, decoder and composition. No candidate generation, refit, E10.5 labels or API requests.',
 'questions':['Which types have weak or unstable observed mean changes?','Which types extrapolate out of the observed late-stage neighborhood?','Does the flow mainly continue mean shifts or expand within-type deviations?','Are speed caps or neural endpoint regression errors concentrated by type?','Would changing only the target eliminate inherited anchor changes?'],
 'reliability':'100 repeated independent half splits of each observed stage within a type; compare half-sample mean-change vectors; 95% threshold is descriptive, not biological-replicate inference.',
 'support':'Mean distance to 10 same-type E9.5 neighbors, excluding the original source index for both source and predicted queries. Compare with the 95th percentile of all E9.5 leave-one-out neighbor distances for that type.',
 'regression':'Saved held-out OT late-anchor endpoints only; compare network velocity to its derived OT label, zero velocity and train-anchor mean velocity. NOT future validation.',
 'limitations':['Being outside E9.5 support is expected for some true future states; it is not proof of over-extrapolation.','PCA and explored data are reused for diagnostics, not claimed as clean validation.','Cell splits lack biological replicate identifiers.','Radial expansion can be biological or reflect barycentric-OT bias; this audit cannot distinguish them.','One neural-to-Gaussian evaluation changed both targets and anchors; no causal attribution from its score difference.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
model=joblib.load(FLOW/'fitted_neural_flow.joblib');net=model['network'];V=model['pca_components'];center=model['center'];scale=model['scale'];types=model['types'];gen=np.load(FLOW/'generation_parameters.npz')
src=gen['uniform_source_indices'];union=gen['union_source_indices'];lookup=np.searchsorted(union,src);future=gen['future_latent'][lookup];donor=gen['donor_indices'][lookup]
Z=[];labels=[];inputs=[FLOW/'fitted_neural_flow.joblib',FLOW/'generation_parameters.npz',FLOW/'neural_ot_E10.5.h5ad',BEST/'neural_ot_decode_E10.5.h5ad']
for stage in ['E8.5','E9.5']:
 file=ROOT/f'data/raw/T1/{stage}_RNA.h5ad';a=ad.read_h5ad(file);Z.append(np.asarray(sp.csr_matrix(a.X)@V.T));labels.append(a.obs['celltype'].astype(str).to_numpy());inputs.append(file);del a
anchor=ad.read_h5ad(FLOW/'neural_ot_E10.5.h5ad');scored=ad.read_h5ad(BEST/'neural_ot_decode_E10.5.h5ad');assert anchor.var_names.equals(scored.var_names)
za=anchor.X@V.T;decoded=scored.X@V.T;original=Z[1][src];outlabels=labels[1][src];shared=np.isin(outlabels,types);rows=[];cell={};start=time.monotonic()
def cosine(a,b):return np.sum(a*b,axis=-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-12)
def cov(x):return np.cov(x,rowvar=False,bias=True)
def desc(x):return {'mean':float(np.mean(x)),'median':float(np.median(x)),'p90':float(np.quantile(x,.9)),'max':float(np.max(x))}
for k,c in enumerate(types):
 E=Z[0][labels[0]==c];late_indices=np.flatnonzero(labels[1]==c);L=Z[1][late_indices];ix=np.flatnonzero(outlabels==c);source_pos=np.searchsorted(late_indices,src[ix]);O=original[ix];F=future[ix];D=decoded[ix];A=za[ix]
 mu0=E.mean(0);mu1=L.mean(0);d=mu1-mu0;shift=F-O;radial=O-mu1
 rng=np.random.default_rng(SEED+k);splitcos=[];halves=[]
 for rep in range(100):
  ie=rng.permutation(len(E));il=rng.permutation(len(L));h0=len(E)//2;h1=len(L)//2
  d0=L[il[:h1]].mean(0)-E[ie[:h0]].mean(0);d1=L[il[h1:]].mean(0)-E[ie[h0:]].mean(0);splitcos.append(float(cosine(d0,d1)));halves.append([d0,d1])
 se=np.sqrt(E.var(0,ddof=1)/len(E)+L.var(0,ddof=1)/len(L));weak=np.abs(d)<2*se
 mean_change_energy_weak=float(np.sum(d[weak]**2)/max(d@d,1e-12));forecast_mean=shift.mean(0)
 netinputs=np.zeros((len(O),20+len(types)),dtype=np.float32);netinputs[:,20+k]=1
 position=O.copy();cap_events=[];speed=[]
 for step in range(8):
  netinputs[:,:20]=(position-center)/scale;vel=net.predict(netinputs)*scale;norm=np.linalg.norm(vel,axis=1);cap_events.append(norm>model['caps'][c]);speed.append(norm)
  vel*=np.minimum(1,model['caps'][c]/np.maximum(norm,1e-12))[:,None];position+=.5/8*vel
 replay=float(np.max(np.abs(position-F)));assert replay<1e-5,replay
 nn=NearestNeighbors(n_neighbors=min(11,len(L)),algorithm='brute').fit(L)
 def distances(query,exclude):
  ds,ids=nn.kneighbors(query);result=[]
  for dd,jj,ex in zip(ds,ids,exclude):result.append(dd[jj!=ex][:min(10,len(L)-1)].mean())
  return np.asarray(result)
 loo=distances(L,np.arange(len(L)));threshold=np.quantile(loo,.95);base=loo[source_pos];f_dist=distances(F,source_pos);decoded_dist=distances(D,source_pos)
 fit=model['pairs'][c];mask=fit['regression_validation_anchor'];target=fit['velocity'];late=Z[1][fit['late_indices']];f=np.zeros((len(late),20+len(types)),dtype=np.float32);f[:,:20]=(late-center)/scale;f[:,20+k]=1;pred=net.predict(f)*scale
 vmse=float(np.mean(((pred[mask]-target[mask])/scale)**2));zero=float(np.mean((target[mask]/scale)**2));constant=float(np.mean(((target[~mask].mean(0)-target[mask])/scale)**2))
 shifted_center=F-F.mean(0);centered=O-O.mean(0);radial_gain=np.sum(shift*radial,axis=1)/np.maximum(np.sum(radial**2,axis=1),1e-12)
 type_rec={'celltype':c,'n_early':len(E),'n_late':len(L),'n_output':len(ix),'unique_output_sources':len(np.unique(src[ix])),
  'observed_mean_shift_norm':float(np.linalg.norm(d)),'observed_mean_shift_split_cosine':desc(splitcos),'split_cosine_below_0_8_fraction':float(np.mean(np.array(splitcos)<.8)),
  'mean_change_energy_in_weak_PC_axes':mean_change_energy_weak,'forecast_mean_energy_in_weak_PC_axes':float(np.sum(forecast_mean[weak]**2)/max(forecast_mean@forecast_mean,1e-12)),
  'mean_forecast_to_observed_drift_cosine':float(cosine(forecast_mean,d)),'mean_forecast_projection_in_observed_stage_units':float(forecast_mean@d/max(d@d,1e-12)),
  'individual_motion_norm':desc(np.linalg.norm(shift,axis=1)),'individual_motion_to_observed_mean_direction_cosine':desc(cosine(shift,d)),
  'mean_radial_gain':float(np.mean(radial_gain)),'radial_outward_fraction':float(np.mean(radial_gain>0)),
  'target_to_source_variance_trace_ratio':float(np.trace(cov(F))/np.trace(cov(O))),
  'decoded_to_source_variance_trace_ratio':float(np.trace(cov(D))/np.trace(cov(O))),
  'ot_ancestor_to_early_anchor_variance_trace_ratio':float(np.trace(cov(fit['ancestor']))/np.trace(cov(Z[0][fit['early_indices']]))),
  'cap_active_fraction_of_steps':float(np.mean(cap_events)),'cap_active_any_step_fraction':float(np.any(cap_events,axis=0).mean()),
  'support_threshold_95':float(threshold),'source_outside_95_fraction':float(np.mean(base>threshold)),
  'future_outside_95_fraction':float(np.mean(f_dist>threshold)),'decoded_outside_95_fraction':float(np.mean(decoded_dist>threshold)),
  'future_knn_distance_over_source':desc(f_dist/np.maximum(base,1e-12)),
  'regression_validation_anchors':int(mask.sum()),'heldout_endpoint_velocity_scaled_mse':vmse,'heldout_endpoint_mse_over_zero':vmse/zero,'heldout_endpoint_mse_over_train_mean':vmse/max(constant,1e-12),
  'legacy_anchor_to_zero_motion_target_mean_distance':float(np.linalg.norm(A-O,axis=1).mean()),'legacy_anchor_to_current_target_mean_distance':float(np.linalg.norm(A-F,axis=1).mean()),
  'source_donor_identity_changed_fraction':float(np.mean(donor[ix]!=src[ix])),
  'forecast_replay_max_abs_error':replay}
 rows.append(type_rec)
 cell[c]={'output_rows':ix,'source_indices':src[ix],'displacement':shift,'radial_gain':radial_gain,'future_neighbor_distance':f_dist,'source_neighbor_distance':base,'decoded_neighbor_distance':decoded_dist,'cap_active_steps':np.sum(cap_events,axis=0),'mean_shift_split_halves':np.asarray(halves)}
 print(c,'mean drift cosine',round(type_rec['mean_forecast_to_observed_drift_cosine'],3),'variance ratio',round(type_rec['target_to_source_variance_trace_ratio'],3),'outside95',round(type_rec['future_outside_95_fraction'],3),'splitcos',round(np.median(splitcos),3),flush=True)
flat={f'{c}__{key}':v for c,values in cell.items() for key,v in values.items()};np.savez_compressed(OUT/'cell_level_audit.npz',**flat)
report={'plan':PLAN,'rows':rows,'overall':{'n_output':len(src),'n_shared':int(shared.sum()),'unique_shared_sources':len(np.unique(src[shared])),'n_unshared_unchanged':int((~shared).sum()),'forecast_replay_max_abs_error':max(r['forecast_replay_max_abs_error'] for r in rows),
 'source_outside_fraction':float(np.average([r['source_outside_95_fraction'] for r in rows],weights=[r['n_output'] for r in rows])),
 'target_outside_fraction':float(np.average([r['future_outside_95_fraction'] for r in rows],weights=[r['n_output'] for r in rows])),
 'decoded_outside_fraction':float(np.average([r['decoded_outside_95_fraction'] for r in rows],weights=[r['n_output'] for r in rows]))},
 'elapsed_seconds':time.monotonic()-start,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','anndata','joblib']},'official_activity':'none'}
(OUT/'audit_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report['overall']),flush=True)
