"""Compare frozen E9.25 predictions across two cohorts and audit the training trend."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.linalg import null_space
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from ablate_external_r40 import pooled_correction
from expanded_protection_core import fit_protection
from external_heart_halfday import log_normalize
from external_heart_stages import ROOT, OUT, DATA, load_stage, digest
from residual_axis_core import estimate_axis, mean_and_variance
from validate_population_state_residual import evaluate

DEST = ROOT/'analysis/results/external_e925_paired'
TARGET = ROOT/'data/external/GSM6235983'
ABLATION = OUT/'r40_ablation'


def write(name, value):
    (DEST/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def originals():
    manifest = json.loads((OUT/'frozen_fit.json').read_text())
    paths = dict(neural=OUT/'neural_decode.npy', group=ABLATION/'group.npy', r40=OUT/'r40_refit.npy')
    group_hash = json.loads((ABLATION/'freeze.json').read_text())['prediction_sha256']['group']
    hashes = {k:digest(p) for k,p in paths.items()}
    assert hashes['group']==group_hash
    for k in ['neural','r40']:
        assert hashes[k]==manifest['sha256'][paths[k].name]
    assert digest(OUT/'fit_indices.npz')==manifest['sha256']['fit_indices.npz']
    return paths, hashes, manifest


def diagnose():
    paths, hashes, manifest = originals()
    fit = np.load(OUT/'fit_indices.npz')
    early, late = [load_stage(stage,fit['panel']) for stage in manifest['stages']]
    groups = [cdist(x@fit['pca_basis'].T,fit['cluster_centers']).argmin(1) for x in (early,late)]
    K = len(fit['cluster_centers'])
    n = np.stack([np.bincount(g,minlength=K) for g in groups])
    freq = n/n.sum(1,keepdims=True)
    keep = np.flatnonzero(n.min(0)>=64)
    p = freq[:,keep]
    coverage = p.sum(1)
    conditional = p/coverage[:,None]
    q = conditional.mean(0)
    means, variances = [], []
    for x,g in zip((early,late),groups):
        pairs = [mean_and_variance(x[g==k]) for k in keep]
        means.append([m for m,v in pairs])
        variances.append([v for m,v in pairs])
    m0,m1 = np.asarray(means)
    def decompose(weights):
        within = weights.mean(0)@(m1-m0)
        composition = (weights[1]-weights[0])@((m0+m1)*.5)
        assert np.allclose(within+composition,weights[1]@m1-weights[0]@m0)
        return within,composition
    w,c = decompose(p)
    wc,cc = decompose(conditional)
    global_fit = estimate_axis(early,late,np.empty((0,early.shape[1])))
    difference = global_fit['history']
    rare = difference-w-c
    observed_rare = []
    for x,g in zip((early,late),groups):
        observed_rare.append(np.asarray(x[~np.isin(g,keep)].sum(0,dtype=np.float64)).ravel()/x.shape[0])
    assert np.allclose(rare,observed_rare[1]-observed_rare[0],atol=1e-9)
    guard = fit_protection(late,fit['pca_basis'],manifest['seed'])['basis']
    def axis_and_length(history):
        coeff = guard@history
        length = np.linalg.norm(coeff)
        unit = coeff/length
        return unit@guard,float(length),null_space(unit[None,:]).T@guard
    old_axis,old_length,_ = axis_and_length(global_fit['shrunken_history'])
    signed = {k:float(v@old_axis) for k,v in dict(within=w,composition=c,remainder=rare,total=difference).items()}
    signed_cond = dict(within=float(wc@old_axis),composition=float(cc@old_axis))
    frac = abs(signed['composition'])/sum(abs(signed[k]) for k in ('within','composition','remainder'))
    cond_frac = abs(signed_cond['composition'])/sum(map(abs,signed_cond.values()))
    result = dict(counts=n.tolist(), groups_eligible=keep.tolist(), coverage=coverage.tolist(), signed=signed,
        signed_conditional=signed_cond, absolute_composition_fraction=float(frac), conditional_fraction=float(cond_frac),
        original_length=old_length, hashes=hashes, protocol_sha256=digest(DEST/'protocol.txt'))
    realized = (np.load(paths['r40']).mean(0,dtype=float)
                - np.load(paths['group']).mean(0,dtype=float))
    realized_unit = realized/np.linalg.norm(realized)
    components = dict(within=w,composition=c,remainder=rare,total=difference)
    result['actual_correction'] = dict(mean_norm=float(np.linalg.norm(realized)),
        axis_cosine=float(realized_unit@old_axis),
        signed={k:float(v@realized_unit) for k,v in components.items()},
        cosines={k:float((v@realized_unit)/np.linalg.norm(v)) for k,v in components.items()})
    if max(frac,cond_frac)>=.25:
        se2 = np.sum((q*q)[None,:,None]*np.asarray(variances)/n[:,keep,None],axis=(0,1))
        tau2 = max(0.,float(np.mean(wc*wc-se2)))
        stable = wc*np.divide(tau2,tau2+se2,out=np.zeros_like(se2),where=tau2+se2>0)
        axis,length,orthogonal = axis_and_length(stable)
        group = np.load(paths['group'])
        base = late[fit['source']].toarray()
        candidate,shift = pooled_correction(group,base.mean(0,dtype=float),axis,orthogonal,length,manifest['horizon'])
        assert np.isfinite(candidate).all() and np.array_equal(group>0,candidate>0)
        assert np.allclose(np.expm1(candidate.astype(float)).sum(1),10000,rtol=1e-6)
        path = DEST/'fixed_composition.npy'
        np.save(path,candidate)
        result['candidate'] = dict(sha256=digest(path),axis_cosine=float(axis@old_axis),length=length,shift=shift,
                                   n_changed=int(np.any(candidate!=group,axis=1).sum()))
    write('training_diagnosis.json',result)
    print(json.dumps(result,indent=2),flush=True)


def common_panel(fit):
    names = np.array([s.split('|')[-1] for s in (DATA/'genes.txt').read_text().splitlines()])[fit['panel']]
    features = pd.read_csv(TARGET/'features.tsv.gz',sep='\t',header=None,keep_default_na=False)
    genes = features.loc[features[2]=='Gene Expression',1]
    a,b = Counter(names),Counter(genes)
    lookup = {v:i for i,v in genes.items() if b[v]==1}
    ia = np.array([i for i,v in enumerate(names) if a[v]==1 and v in lookup])
    ib = np.array([lookup[v] for v in names[ia]])
    assert np.array_equal(names[ia],features.iloc[ib,1].to_numpy())
    return ia,ib,len(features)


def score(cohort):
    paths, hashes, manifest = originals()
    diagnosis = json.loads((DEST/'training_diagnosis.json').read_text())
    assert hashes==diagnosis['hashes'] and digest(DEST/'protocol.txt')==diagnosis['protocol_sha256']
    if 'candidate' in diagnosis:
        paths['fixed'] = DEST/'fixed_composition.npy'
        assert digest(paths['fixed'])==diagnosis['candidate']['sha256']
    fit = np.load(OUT/'fit_indices.npz')
    ia,ib,nfeatures = common_panel(fit)
    frozen_rows = np.load(OUT/'score_indices.npz')
    ref_rows = frozen_rows['reference']
    assert not np.intersect1d(ref_rows,fit['source']).size
    counts = sparse.load_npz(DATA/'E8.25.npz')
    ref = log_normalize(counts[ref_rows][:,fit['panel']][:,ia].toarray())
    arms = {k:log_normalize(np.expm1(np.load(p)[:,ia].astype(float))) for k,p in paths.items()}
    if cohort=='original':
        target = sparse.load_npz(DATA/'E9.25.npz')[:,fit['panel']][:,ia]
        rows = frozen_rows['target']
        source_path = DATA/'E9.25.npz'
    else:
        source_path = TARGET/'matrix.mtx.gz'
        with gzip.open(source_path,'rb') as handle:
            target = mmread(handle,spmatrix=True).T.tocsr()
        ids = pd.read_csv(TARGET/'barcodes.tsv.gz',header=None)[0]
        assert ids.is_unique and target.shape==(len(ids),nfeatures) and target.data.min()>=0
        target = target[:,ib]
        eligible = np.flatnonzero(np.asarray(target.sum(1)).ravel()>0)
        rows = np.random.default_rng(20261119).choice(eligible,3*1536,replace=False).reshape(3,1536)
    assert rows.shape==(3,1536) and len(np.unique(rows))==rows.size
    scores = [evaluate(arms,log_normalize(target[idx].toarray()),ref,manifest['seed']) for idx in rows]
    np.savez(DEST/f'{cohort}_indices.npz',target=rows,reference=ref_rows,train_genes=ia,external_genes=ib)
    write(f'{cohort}_scores.json',dict(cohort=cohort,number_target=target.shape[0],shared_genes=len(ia),
        panels=scores,counts_sha256=digest(source_path),feature_sha256=digest(TARGET/'features.tsv.gz'),
        reference_sha256=digest(DATA/'E8.25.npz'),script_sha256=digest(Path(__file__))))
    print(cohort,json.dumps(scores[0]),flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action',choices=['diagnose','original','external'])
    action = ap.parse_args().action
    with threadpool_limits(limits=2):
        if action=='diagnose':
            diagnose()
        else:
            score(action)
