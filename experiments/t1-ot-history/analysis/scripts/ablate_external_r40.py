"""Paired 2x2 ablation on frozen external forecasts, using the original score panels."""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from expanded_protection_core import fit_expanded_axis, fit_protection
from external_heart_stages import OUT, digest, load_stage
from protected_residual_decoder import protected_decode
from residual_axis_core import estimate_axis
from validate_population_state_residual import evaluate


def group_correction(early, late, fit, base, neural, guard, seed, horizon):
    centers = fit['cluster_centers']
    groups = [cdist(x @ fit['pca_basis'].T, centers).argmin(1) for x in (early, late)]
    corrected = neural.copy()
    for group in range(len(centers)):
        a, b = [np.flatnonzero(g == group) for g in groups]
        ix = np.flatnonzero(groups[1][fit['source']] == group)
        if min(len(a), len(b)) < 64 or not len(ix):
            continue
        residual = fit_expanded_axis(early[a], late[b], guard, seed=seed+group)
        axis = residual['axis']
        for row in ix:
            goal = base[row] @ axis + horizon * residual['length']
            corrected[row] = protected_decode(neural[row], guard, axis, goal)[0]
    assert np.max(np.abs((corrected.astype(float)-neural) @ guard.T)) < 1e-5
    return corrected


def pooled_correction(start, source_mean, axis, orthogonal, length, horizon):
    shift = .5*((source_mean-start.mean(0,dtype=float)) @ axis + horizon*length)
    corrected = np.stack([protected_decode(x,orthogonal,axis,x@axis+shift)[0] for x in start])
    assert np.max(np.abs((corrected.astype(float)-start) @ orthogonal.T)) < 1e-5
    return corrected, float(shift)


def run():
    folder = OUT / 'r40_ablation'
    folder.mkdir(exist_ok=True)
    frozen = json.loads((OUT/'frozen_fit.json').read_text())
    for name, sha in frozen['sha256'].items():
        assert digest(OUT/name) == sha
    fit = np.load(OUT/'fit_indices.npz')
    seed, horizon = frozen['seed'], frozen['horizon']
    early, late = [load_stage(s,fit['panel']) for s in frozen['stages']]
    base = np.load(OUT/'copy_last.npy')
    assert np.array_equal(base,late[fit['source']].toarray())
    neural = np.load(OUT/'neural_decode.npy')
    guard = fit_protection(late,fit['pca_basis'],seed)['basis']
    group = group_correction(early,late,fit,base,neural,guard,seed,horizon)
    history = estimate_axis(early,late,np.empty((0,early.shape[1])))['shrunken_history']
    coeff = guard @ history
    length = np.linalg.norm(coeff)
    axis = (coeff/length) @ guard
    orthogonal = null_space((coeff/length)[None,:]).T @ guard
    mean = base.mean(0,dtype=float)
    pooled, shift0 = pooled_correction(neural,mean,axis,orthogonal,length,horizon)
    both, shift1 = pooled_correction(group,mean,axis,orthogonal,length,horizon)
    frozen_both = np.load(OUT/'r40_refit.npy')
    max_error = float(abs(both-frozen_both).max())
    assert np.allclose(both,frozen_both,rtol=0,atol=1e-6), max_error
    arms = dict(neural=neural, group=group, pooled=pooled, both=frozen_both)
    hashes = {}
    for key, mat in arms.items():
        assert np.array_equal(neural>0,mat>0)
        assert np.allclose(np.expm1(mat.astype(float)).sum(1),10000,rtol=1e-6)
        if key in ('group','pooled'):
            path = folder/f'{key}.npy'
            np.save(path,mat)
            hashes[key] = digest(path)
    indices = np.load(OUT/'score_indices.npz')
    assert len(np.unique(indices['target'])) == indices['target'].size
    protocol = dict(training=frozen['stages'], target='E9.25 (previously evaluated)',
        seed=seed, horizon=horizon, prediction_sha256=hashes,
        score_indices_sha256=digest(OUT/'score_indices.npz'),script_sha256=digest(Path(__file__)),
        max_error_rebuilt_both=max_error,shift_without_group=shift0,shift_after_group=shift1,
        group_changed_rows=int(np.any(group!=neural,axis=1).sum()),
        pooled_changed_rows=int(np.any(pooled!=neural,axis=1).sum()))
    (folder/'freeze.json').write_text(json.dumps(protocol,indent=2)+'\n')

    ref = late[indices['reference']].toarray()
    target = load_stage('E9.25',fit['panel'])
    prior = json.loads((OUT/'scores.json').read_text())
    old = [prior['primary'],*prior['two_additional_disjoint_target_samples']]
    panels = []
    for i, rows in enumerate(indices['target']):
        scored = evaluate(arms,target[rows].toarray(),ref,seed)
        for key, original in [('neural','neural_decode'),('both','r40_refit')]:
            for metric, value in scored[key].items():
                assert np.isclose(value,old[i][original][metric],atol=1e-6,rtol=1e-6)
        panels.append(scored)
    names = ['de_score','direction','mmd','variogram','mean_rmse','energy']
    deltas = []
    for panel in panels:
        contrasts = {}
        for label, a, b in [('group_alone','group','neural'),('pooled_alone','pooled','neural'),
                            ('pooled_after_group','both','group'),('group_with_pooled','both','pooled')]:
            contrasts[label] = {m:panel[a][m]-panel[b][m] for m in names}
        contrasts['interaction'] = {m:contrasts['pooled_after_group'][m]-contrasts['pooled_alone'][m] for m in names}
        deltas.append(contrasts)
    origin = np.asarray(late.mean(0,dtype=float)).ravel()
    observed = np.asarray(target.mean(0,dtype=float)).ravel()
    projected = {k:float((mat.mean(0,dtype=float)-origin) @ axis) for k,mat in arms.items()}
    projected['observed'] = float((observed-origin) @ axis)
    report = dict(panels=panels,contrasts=deltas,projected_mean_change_from_E825=projected)
    (folder/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps([protocol,panels[0],projected],indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
