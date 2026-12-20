"""Freeze two guarded map artifacts after local gates; never calls the API."""
from pathlib import Path
import ast,json,hashlib
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
import joblib
import anndata as ad
from guarded_distribution_core import fit_guarded,predict_guarded

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/guarded_distribution_round33';FLOW=ROOT/'analysis/results/architecture_round4'
METHODS=['noise_guarded','symmetric_guarded'];NAMES={m:m+'_mmd' for m in METHODS}
checks={n:json.loads((OUT/f'{n}_results.json').read_text()) for n in ['validation','null','sensitivity']}
for m in METHODS:
    assert all(c['comparisons'][m]['passed'] for c in checks.values()),f'{m} failed a local gate'
PLAN={'scope':'Two local T1:P2 candidate files. No API calls and no automatic score submission.',
      'architecture':{'noise_guarded_mmd':'Type-conditional unpaired MMD kernel map with training-only same-time-noise guarded residual amplitude.',
                      'symmetric_guarded_mmd':'Type-conditional pooled-stage kernel displacement jointly fit with forward and reverse MMD; same training-only residual-amplitude calibration.'},
      'fixed':['Original2000 source cells and composition','Original1044 shared-type rows changed;956 nonshared rows frozen','Original neural donor/precorrected expression anchor','PCA20 and positive-support constrained decoder','Future displacement fraction.5'],
      'selection':'Train-only inner positive and same-time negative controls choose alpha in0,.125,.25,.5,1; fewer than32 references/stage falls back to zero residual. No outer-score tuning or handpicked type overrides.',
      'interpretation':'These are technically valid exploratory candidates, not verified future improvements. Similarity must be reviewed before spending two evaluation slots.',
      'limits':['Neither E10.5 labels nor independent embryos available','Past same-stage gains failed official evaluation','Half of a learned map displacement is a future extrapolation assumption, not an identified trajectory','Nonshared cell types and positive support unchanged']}
(OUT/'candidate_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
ns={'np':np,'minimize':minimize,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
for filename,names in [('fit_decoder_t1.py',['evaluate']),('fit_gaussian_transport_t1.py',['optimize'])]:
    tree=ast.parse((ROOT/'analysis/scripts'/filename).read_text())
    for name in names:
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),filename,'exec'),ns)
optimize=ns['optimize'];old=joblib.load(FLOW/'fitted_neural_flow.joblib');V=old['pca_components'];ns['V']=V
X=[];Z=[];labels=[]
for stage in ['E8.5','E9.5']:
    a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X.append(sp.csr_matrix(a.X));Z.append(np.asarray(X[-1]@V.T));labels.append(a.obs['celltype'].astype(str).to_numpy())
gen=np.load(FLOW/'generation_parameters.npz');src=gen['uniform_source_indices'];lookup=np.searchsorted(gen['union_source_indices'],src);oldtarget=gen['future_latent'][lookup]
outlabels=labels[1][src];selected=np.isin(outlabels,old['types']);source=X[1][src].toarray()
legacy=ad.read_h5ad(FLOW/'neural_ot_E10.5.h5ad');best=ad.read_h5ad(ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad');anchor=legacy.X
values={m:best.X.copy() for m in METHODS};targets={m:oldtarget.copy() for m in METHODS};fits={};rows=[];optim=[];replay=0.
unique,first,inverse=np.unique(src,return_index=True,return_inverse=True)
for k,c in enumerate(old['types']):
    pair=old['pairs'][c];rng=np.random.default_rng(2026111703+k)
    ei=np.sort(rng.choice(pair['early_indices'],min(256,len(pair['early_indices'])),replace=False));li=np.sort(rng.choice(pair['late_indices'],min(256,len(pair['late_indices'])),replace=False))
    fits[c]={};ix=np.flatnonzero(outlabels==c)
    for m in METHODS:
        h=fit_guarded(Z[0][ei],Z[1][li],m,seed=2026111703+k);h['early_indices']=ei;h['late_indices']=li;fits[c][m]=h
        assert h['audit']['success'];targets[m][ix]=predict_guarded(Z[1][src[ix]],h,horizon=.5)
    for j,r in enumerate(first):
        if outlabels[r]!=c:continue
        control=optimize(anchor[r],oldtarget[r])[0];replay=max(replay,float(np.max(abs(control-best.X[r]))))
        for m in METHODS:
            pred,conv,accepted,niter=optimize(anchor[r],targets[m][r]);values[m][inverse==j]=pred
            optim.append({'method':m,'source_index':int(src[r]),'type':c,'converged':conv,'accepted':accepted,'iterations':niter})
    for m in METHODS:
        oldmean=best.X[ix].mean(0,dtype=float);newmean=values[m][ix].mean(0,dtype=float);sm=source[ix].mean(0,dtype=float);origz=Z[1][src[ix]]
        rows.append({'method':m,'celltype':c,'n_output':len(ix),'alpha':fits[c][m]['alpha'],'decoded_variance_ratio':float(np.var(values[m][ix]@V.T,axis=0).sum()/np.var(origz,axis=0).sum()),
                     'mean_cell_gene_change_vs_best':float(np.linalg.norm(values[m][ix].astype(float)-best.X[ix],axis=1).mean()),
                     'gene_mean_change_over_best_shift':float(np.linalg.norm(newmean-oldmean)/max(np.linalg.norm(oldmean-sm),1e-12)),
                     'target_change_over_best_motion':float(np.linalg.norm(targets[m][ix]-oldtarget[ix],axis=1).mean()/np.linalg.norm(oldtarget[ix]-origz,axis=1).mean())})
    print(json.dumps({'type':c,'alpha':{m:fits[c][m]['alpha'] for m in METHODS}}),flush=True)
assert replay==0
panel=json.loads((ROOT/'panels/index.json').read_text())['T1:val'];files={};diagnostics={}
for m in METHODS:
    name=NAMES[m];arr=values[m]
    assert np.array_equal(arr[~selected],best.X[~selected]) and np.array_equal(arr>0,best.X>0)
    assert arr.dtype==np.float32 and np.isfinite(arr).all() and arr.min()>=0
    norms=np.expm1(arr.astype(float)).sum(1);assert np.allclose(norms,10000,rtol=1e-6)
    dest=OUT/f'{name}_E10.5.h5ad';result=ad.AnnData(X=arr,obs=best.obs.copy(),var=best.var.copy());result.write_h5ad(dest,compression='gzip',compression_opts=1);check=ad.read_h5ad(dest)
    assert np.array_equal(check.X,arr) and check.var_names.equals(best.var_names) and len(check.obs.columns)==0
    assert check.var_names.tolist()==(ROOT/'panels'/panel['genes_file']).read_text().splitlines() and panel['min_cells']<=check.n_obs<=panel['max_cells']
    files[name]={'path':str(dest),'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    oo=[r for r in optim if r['method']==m];assert all(r['converged'] and r['accepted'] for r in oo)
    diagnostics[name]={'shape':list(arr.shape),'changed_rows':int(np.any(arr!=best.X,axis=1).sum()),'frozen_rows':int((~selected).sum()),'unique_optimized':len(oo),'converged':sum(r['converged'] for r in oo),'accepted':sum(r['accepted'] for r in oo),'row_sum_range':[float(norms.min()),float(norms.max())]}
diff=values[METHODS[1]].astype(float)-values[METHODS[0]];shift=values[METHODS[0]].astype(float)-source
similarity={'relative_full_gene_difference_norm':float(np.linalg.norm(diff)/np.linalg.norm(shift)),
            'mean_cell_difference_on_shared':float(np.linalg.norm(diff[selected],axis=1).mean()),
            'changed_rows_between_candidates':int(np.any(values[METHODS[0]]!=values[METHODS[1]],axis=1).sum()),
            'mean_change_cosine':float(np.dot((values[METHODS[0]].astype(float)-source).mean(0),(values[METHODS[1]].astype(float)-source).mean(0))/(np.linalg.norm((values[METHODS[0]].astype(float)-source).mean(0))*np.linalg.norm((values[METHODS[1]].astype(float)-source).mean(0))))}
joblib.dump(fits,OUT/'candidate_fits.joblib',compress=3)
np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,selected=selected,original_target=oldtarget,**{m+'_target':v for m,v in targets.items()})
inputs=[FLOW/'fitted_neural_flow.joblib',FLOW/'generation_parameters.npz',FLOW/'neural_ot_E10.5.h5ad',ROOT/'analysis/results/decoder_round6/neural_ot_decode_E10.5.h5ad']+[ROOT/'analysis/scripts'/f for f in ['guarded_distribution_core.py','distribution_map_core.py','fit_decoder_t1.py','fit_gaussian_transport_t1.py']]+[ROOT/f'data/raw/T1/{s}_RNA.h5ad' for s in ['E8.5','E9.5']]
manifest={**PLAN,'models':{NAMES[m]:{'architecture':PLAN['architecture'][NAMES[m]]} for m in METHODS},'files':files,'diagnostics':diagnostics,'by_type':rows,'candidate_similarity':similarity,'baseline_replay_max_error':replay,
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'official_evaluation':'not_submitted; no API calls'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optim,indent=2)+'\n')
print(json.dumps({'diagnostics':diagnostics,'similarity':similarity}),flush=True)
