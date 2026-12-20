"""Release exactly one pooled-change direction; preserve the other49 coordinates."""
from pathlib import Path
import hashlib, json, time
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
from residual_axis_core import estimate_axis
from scipy.linalg import null_space
from protected_residual_decoder import protected_decode
from validate_population_state_residual import evaluate

ROOT = Path(__file__).resolve().parents[2]; R = ROOT/'analysis/results'
PREV = R/'population_state_round38'; OUT = R/'population_direction_round40'; OUT.mkdir(exist_ok=True)
PLAN = {'scope': 'Exploratory response to round39: about93% of pooled historical mean-shift squared norm lies in protected50D. Five reused historical folds, no independent future validation.',
        'architecture': 'Start expanded50; release exactly ONE direction inside its protected50D basis, aligned with globally empirical-Bayes-shrunk historical mean change. Preserve the49 orthogonal coordinates. Target pooled coordinate = source mean + historical projected change; subtract current predicted coordinate, apply HALF the missing shift. All cells use the same target increment.',
        'fixed': {'missing_shift_fraction': .5, 'observed_horizon': 1., 'future_horizon': .5},
        'controls': 'Same saved source, target, donor and baseline expression as round38. No cell-type reweighting, no new genes activated, no nonlinear-flow replacement.',
        'gate': 'Pooled DE average gain>=.01 and >=4/5 wins vs expanded50; MMD/variogram/meanRMSE <=1.01x, direction loss<=.005. Inspect shared-type negative effects separately. Same-stage null required before a recommendation.',
        'risk': 'Historical population differences can be composition or batch effects rather than a shared developmental program. Uniform coordinate correction is an approximation and can distort individual lineages. Two stages do not validate future continuation.',
        'official_activity': 'none'}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
datasets=[ad.read_h5ad(ROOT/f'data/raw/T1/{s}_RNA.h5ad') for s in ['E8.5','E9.5']]
X=[sp.csr_matrix(a.X) for a in datasets];labels=[a.obs['celltype'].astype(str).to_numpy() for a in datasets];del datasets
split=np.load(R/'validation_round11/split_indices.npz')
for fold in range(5):
    if (OUT/f'fold{fold}_results.json').exists(): continue
    start=time.monotonic(); saved=np.load(PREV/f'fold{fold}_predictions.npz')
    source_idx=saved['source_indices'];target_idx=saved['target_indices'];base=saved['expanded50']
    train=[split[f'outer{fold}_stage{s}_train'] for s in range(2)]
    assert not len(np.intersect1d(train[0],source_idx)) and not len(np.intersect1d(train[1],target_idx))
    Q=joblib.load(R/f'expanded_protection_round36/fold{fold}_protection.joblib')['basis']
    fit=estimate_axis(X[0][train[0]],X[1][train[1]],np.empty((0,Q.shape[1])))
    coeff=Q@fit['shrunken_history']; length=float(np.linalg.norm(coeff)); assert length>1e-10
    axis=(coeff/length)@Q
    guard=null_space((coeff/length)[None,:]).T@Q
    assert guard.shape[0]==49 and np.max(abs(guard@axis))<1e-10
    fit.update(axis=axis,length=length,guard=guard,protected_history_fraction=float(np.linalg.norm(Q@fit['history'])**2/np.linalg.norm(fit['history'])**2))
    Q=guard
    joblib.dump(fit,OUT/f'fold{fold}_axis.joblib',compress=3)
    ref=X[0][source_idx].toarray();truth=X[1][target_idx].toarray();axis=fit['axis']
    desired=float(ref.mean(0,dtype=float)@axis+fit['length']);existing=float(base.mean(0,dtype=float)@axis)
    shift=.5*(desired-existing);targets=base.astype(float)@axis+shift
    identity,diag=protected_decode(base[0],Q,axis,float(base[0].astype(float)@axis))
    assert np.array_equal(identity,base[0])
    outputs=[protected_decode(b,Q,axis,t) for b,t in zip(base,targets)]
    pred=np.stack([o for o,_ in outputs]);error=float(np.max(abs((pred.astype(float)-base)@Q.T)))
    assert error<=1e-5 and np.array_equal(pred>0,base>0)
    assert np.allclose(np.expm1(pred.astype(float)).sum(1),10000,rtol=1e-6)
    np.savez_compressed(OUT/f'fold{fold}_predictions.npz',population_direction=pred,source_indices=source_idx,target_indices=target_idx)
    full=evaluate({'population_direction':pred},truth,ref,2026111900+fold)
    types=joblib.load(R/f'neural_validation_round16/fold{fold}_neural_flow.joblib')['types']
    es=np.isin(labels[0][source_idx],types);ls=np.isin(labels[1][target_idx],types)
    shared=evaluate({'population_direction':pred[es]},truth[ls],ref[es],2026111900+fold)
    report={'fold':fold,'all_types':full,'shared_types':shared,'axis_length':fit['length'],'desired_mean':desired,'baseline_mean':existing,'applied_target_shift':shift,
            'realized_mean':float(pred.mean(0,dtype=float)@axis),'accepted':sum(d['accepted'] for _,d in outputs),'converged':sum(d['converged'] for _,d in outputs),
            'protected_error':error,'prediction_sha256':hashlib.sha256(pred.tobytes()).hexdigest(),'elapsed':time.monotonic()-start}
    (OUT/f'fold{fold}_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
