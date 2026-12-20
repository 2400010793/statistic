"""Frozen half-day forecast and independent cardiac cohort scoring."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.linalg import null_space
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from ablate_external_r40 import group_correction, pooled_correction
from expanded_protection_core import fit_protection
from external_heart_stages import ROOT, DATA, OUT, digest, load_stage
from fit_external_heart_holdout import SEED, fit_velocity
from residual_axis_core import decode, estimate_axis
from soft_pair_flow_core import predict_flow
from validate_population_state_residual import evaluate

DEST = ROOT/'analysis/results/external_heart_halfday'
TARGET = ROOT/'data/external/GSM6235982'
DURATION = .5*(8.75-8.25)/(8.25-7.75)
ARMS = ('neural','group','both')


def fit_predictions():
    old = json.loads((OUT/'frozen_fit.json').read_text())
    assert digest(OUT/'fit_indices.npz') == old['sha256']['fit_indices.npz']
    fit = np.load(OUT/'fit_indices.npz')
    early, late = [load_stage(s,fit['panel']) for s in old['stages']]
    basis = fit['pca_basis']
    zs = [x@basis.T for x in (early,late)]
    labels = [cdist(z,fit['cluster_centers']).argmin(1) for z in zs]
    rng = np.random.default_rng(SEED)
    # Advance through the original PCA sampling, reusing the frozen basis and centroids.
    for x in (early,late):
        rng.choice(x.shape[0], min(1500,x.shape[0]), replace=False)
    model, epoch = fit_velocity(zs,labels,rng)
    source = rng.choice(late.shape[0],512,replace=False)
    assert epoch == old['neural_epoch'] and np.array_equal(source,fit['source'])
    base = late[source].toarray()
    neural = base.copy()
    for k in model['types']:
        rows = np.flatnonzero(labels[1][source]==k)
        if not len(rows):
            continue
        pool = np.flatnonzero(labels[1]==k)
        forecast = predict_flow(model,zs[1][source[rows]],k,DURATION)
        distance = cdist(forecast,zs[1][pool],'sqeuclidean')
        neighbours = np.argsort(distance,axis=1)[:,:5]
        for j,row in enumerate(rows):
            near = neighbours[j]
            d = distance[j,near]
            w = np.exp(-(d-d.min())/max(np.median(d),1e-8))
            donor = pool[rng.choice(near,p=w/w.sum())]
            original = late[donor].toarray().ravel()
            diff = (forecast[j]-zs[1][donor])@basis
            gain = np.exp(np.clip(.5*diff/(original+.25),-np.log(2),np.log(2)))
            counts = np.expm1(original*gain)
            anchor = np.log1p(10000*counts/counts.sum()).astype(np.float32)
            neural[row] = decode(anchor,forecast[j],basis)[0]
    guard = fit_protection(late,basis,SEED)['basis']
    group = group_correction(early,late,fit,base,neural,guard,SEED,DURATION)
    history = estimate_axis(early,late,np.empty((0,early.shape[1])))['shrunken_history']
    coeff = guard@history
    length = np.linalg.norm(coeff)
    axis = (coeff/length)@guard
    orthogonal = null_space((coeff/length)[None,:]).T@guard
    both, shift = pooled_correction(group,base.mean(0,dtype=float),axis,orthogonal,length,DURATION)
    hashes = {}
    for key,val in zip(ARMS,(neural,group,both)):
        assert np.isfinite(val).all() and np.array_equal(val>0,neural>0)
        assert np.allclose(np.expm1(val.astype(float)).sum(1),10000,rtol=1e-6)
        path = DEST/f'{key}.npy'
        np.save(path,val)
        hashes[key]=digest(path)
    record = dict(training=old['stages'], horizon=DURATION, target='E8.75', sha256=hashes,
                  n_group_changed=int(np.any(group!=neural,axis=1).sum()), n_pooled_changed=int(np.any(both!=group,axis=1).sum()),
                  pooled_increment=shift, epoch=epoch, protocol_sha256=digest(DEST/'protocol.txt'),
                  fit_indices_sha256=digest(OUT/'fit_indices.npz'), script_sha256=digest(Path(__file__)))
    (DEST/'frozen_fit.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Frozen',record,flush=True)


def log_normalize(counts):
    counts = counts.astype(np.float64)
    total = counts.sum(1,keepdims=True)
    assert total.min()>0
    return np.log1p(counts*(10000/total)).astype(np.float32)


def score_predictions():
    frozen = json.loads((DEST/'frozen_fit.json').read_text())
    assert digest(DEST/'protocol.txt') == frozen['protocol_sha256']
    for key in ARMS:
        assert digest(DEST/f'{key}.npy') == frozen['sha256'][key]
    fit = np.load(OUT/'fit_indices.npz')
    train = np.array([name.split('|')[-1] for name in (DATA/'genes.txt').read_text().splitlines()])[fit['panel']]
    features = pd.read_csv(TARGET/'features.tsv.gz',sep='\t',header=None,keep_default_na=False)
    target_symbols = features.loc[features[2]=='Gene Expression',1]
    train_counts = Counter(train)
    target_counts = Counter(target_symbols)
    target_index = {s:i for i,s in target_symbols.items() if target_counts[s]==1}
    train_ix = np.array([i for i,s in enumerate(train) if train_counts[s]==1 and s in target_index])
    target_ix = np.array([target_index[train[i]] for i in train_ix])
    assert np.array_equal(train[train_ix], features.iloc[target_ix,1].to_numpy())
    with gzip.open(TARGET/'matrix.mtx.gz','rb') as handle:
        target = mmread(handle).T.tocsr()
    ids = pd.read_csv(TARGET/'barcodes.tsv.gz',header=None,sep='\t')[0]
    assert ids.is_unique and target.shape==(len(ids),len(features)) and target.data.min()>=0
    target = target[:,target_ix]
    eligible = np.flatnonzero(np.asarray(target.sum(1)).ravel()>0)
    ix = np.random.default_rng(SEED+1).choice(eligible,3*1536,replace=False).reshape(3,1536)
    ref_ix = np.load(OUT/'score_indices.npz')['reference']
    assert not np.intersect1d(ref_ix,fit['source']).size and len(np.unique(ix))==ix.size
    late = load_stage('E8.25',fit['panel'])
    ref = log_normalize(np.expm1(late[ref_ix][:,train_ix].toarray().astype(float)))
    arms = {}
    for key in ARMS:
        x = np.load(DEST/f'{key}.npy')
        arms[key] = log_normalize(np.expm1(x[:,train_ix].astype(float)))
    panels = []
    for rows in ix:
        panels.append(evaluate(arms,log_normalize(target[rows].toarray()),ref,SEED))
    np.savez(DEST/'evaluation_indices.npz',target=ix,reference=ref_ix,train_genes=train_ix,target_genes=target_ix)
    files = ['sample.soft','matrix.mtx.gz','barcodes.tsv.gz','features.tsv.gz']
    result = dict(primary=panels[0],sensitivity=panels[1:],sample='GSM6235982',source_cells=512,
                  target_cells=len(ids),eligible_cells=len(eligible),shared_genes=len(train_ix),
                  training_genes=len(train),input_sha256={p:digest(TARGET/p) for p in files})
    (DEST/'scores.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['fit','score'])
    with threadpool_limits(limits=2):
        (fit_predictions if parser.parse_args().action=='fit' else score_predictions)()
