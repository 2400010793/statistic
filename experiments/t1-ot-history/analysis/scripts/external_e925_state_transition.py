"""Forecast state shares from early snapshots, then score fixed, group-weighted R40 cells."""
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmread
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from external_e925_composition_oracle import SAVE as ORACLE, SEED, N_GROUPS, kernel_scores
from external_e925_paired import DATA, DEST, OUT, TARGET, digest, log_normalize, originals

SAVE = DEST.parent/'external_e925_state_transition'


def write_json(name,value):
    (SAVE/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def similarity_share(z, labels):
    coords = np.vstack(z)
    stages = np.repeat([0,1],[len(x) for x in z])
    oof = np.full(len(stages),np.nan)
    for fold,(train,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(coords,stages)):
        counts = np.bincount(stages[train])
        weights = len(train)/(2*counts[stages[train]])
        clf = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,
            l2_regularization=5,learning_rate=.05,random_state=SEED+fold,early_stopping=False)
        clf.fit(coords[train],stages[train],sample_weight=weights)
        oof[test] = clf.predict_proba(coords[test])[:,1]
    assert np.isfinite(oof).all()
    prob = np.clip(oof[stages==1],1e-5,1-1e-5)
    weights = np.sqrt(np.clip(prob/(1-prob),.25,4))
    return np.bincount(labels[1],weights=weights,minlength=N_GROUPS)/weights.sum()


def transition_matrix(z,labels,freq):
    present = [np.flatnonzero(p>0) for p in freq]
    means = [np.stack([x[g==k].mean(0,dtype=float) for k in nonempty])
             for x,g,nonempty in zip(z,labels,present)]
    cost = cdist(*means,metric='sqeuclidean')
    eps = .1*np.median(cost[cost>0])
    a,b = (p[nonempty] for p,nonempty in zip(freq,present))
    kernel = -cost/eps
    v = np.zeros(len(b))
    for step in range(10000):
        u = np.log(a)-logsumexp(kernel+v[None,:],axis=1)
        v = np.log(b)-logsumexp(kernel+u[:,None],axis=0)
        if step%20==0:
            mass = np.exp(kernel+u[:,None]+v[None,:])
            if max(np.abs(mass.sum(1)-a).max(),np.abs(mass.sum(0)-b).max()) < 1e-10:
                break
    else:
        raise RuntimeError('Group OT did not converge')
    matrix = np.eye(N_GROUPS)
    matrix[present[0]] = 0
    matrix[np.ix_(*present)] = mass/mass.sum(1,keepdims=True)
    assert np.allclose(matrix.sum(1),1) and np.allclose(freq[0]@matrix,freq[1],atol=1e-8)
    return matrix,eps


def fit_weights():
    paths,hashes,manifest = originals()
    fit = np.load(OUT/'fit_indices.npz')
    panel = np.load(DEST/'original_indices.npz')['train_genes']
    rng = np.random.default_rng(SEED)
    counts = [sparse.load_npz(DATA/f'{s}.npz')[:,fit['panel']][:,panel] for s in manifest['stages']]
    train = np.vstack([log_normalize(x[rng.choice(x.shape[0],1500,replace=False)].toarray()) for x in counts])
    basis = PCA(20,svd_solver='randomized',random_state=SEED).fit(train)
    cluster = KMeans(N_GROUPS,n_init=10,random_state=SEED).fit(basis.transform(train))
    z = [np.vstack([basis.transform(log_normalize(x[i:i+512].toarray())) for i in range(0,x.shape[0],512)]) for x in counts]
    labels = [cluster.predict(x) for x in z]
    freq = np.stack([np.bincount(g,minlength=N_GROUPS)/len(g) for g in labels])
    matrix,eps = transition_matrix(z,labels,freq)
    shares = dict(carry=freq[1],similarity=similarity_share(z,labels),transition=freq[1]@matrix@matrix)
    x = log_normalize(np.expm1(np.load(paths['r40'])[:,panel].astype(float)))
    g = cluster.predict(basis.transform(x))
    n = np.bincount(g,minlength=N_GROUPS)
    states, weights = {}, {'uniform':np.full(len(g),1/len(g))}
    for name,share in shares.items():
        missing = share[n==0].sum()
        assert np.isclose(share.sum(),1) and 0 <= missing < 1
        w = share[g]/((1-missing)*n[g])
        assert np.allclose(w.sum(),1) and w.min()>=0
        weights[name] = w
        states[name] = dict(raw=share.tolist(),realized=np.bincount(g,weights=w,minlength=N_GROUPS).tolist(),
                            missing=float(missing),effective_cells=float(1/(w@w)))
    np.savez(SAVE/'weights.npz',groups=g,**weights)
    freeze=dict(states=states,r40_cells=n.tolist(),stage_frequencies=freq.tolist(),matrix=matrix.tolist(),
                one_step=(freq[1]@matrix).tolist(),epsilon=eps,weights_sha256=digest(SAVE/'weights.npz'),
                protocol_sha256=digest(SAVE/'protocol.txt'),r40_sha256=hashes['r40'],script_sha256=digest(Path(__file__)))
    write_json('freeze.json',freeze)
    return x


def score(x):
    freeze=json.loads((SAVE/'freeze.json').read_text())
    assert digest(SAVE/'weights.npz')==freeze['weights_sha256']
    w=np.load(SAVE/'weights.npz')
    weights={k:w[k] for k in ('uniform','carry','similarity','transition')}
    oracle=json.loads((ORACLE/'results.json').read_text())
    original_splits=np.load(ORACLE/'splits.npz')
    fit=np.load(OUT/'fit_indices.npz')
    result={}
    for c in ('original','external'):
        ix=np.load(DEST/f'{c}_indices.npz')
        old=json.loads((DEST/f'{c}_scores.json').read_text())
        if c=='original':
            path=DATA/'E9.25.npz'
            target=sparse.load_npz(path)[:,fit['panel']][:,ix['train_genes']]
        else:
            path=TARGET/'matrix.mtx.gz'
            with gzip.open(path,'rb') as f:
                target=mmread(f,spmatrix=True).T.tocsr()[:,ix['external_genes']]
        assert digest(path)==old['counts_sha256']
        folds=[]
        for i,prior in enumerate(oracle['cohorts'][c]):
            assert freeze['r40_cells']==prior['states']['r40']['n']
            truth=np.array(prior['eval_shares'])
            tv={k:float(np.abs(np.bincount(w['groups'],weights=val,minlength=N_GROUPS)-truth).sum()/2) for k,val in weights.items()}
            assert np.isclose(tv['uniform'],prior['states']['r40']['tv_before'])
            batches=[]
            for idx,orig in zip(original_splits[f'{c}_eval_{i}'].reshape(3,1536),prior['batches'],strict=True):
                scores=kernel_scores(log_normalize(target[idx].toarray()),{'r40':(x,weights)})['r40']
                assert np.isclose(scores['uniform']['mmd2'],orig['r40']['uniform']['mmd2'],atol=1e-8)
                batches.append(scores)
            folds.append(dict(tv=tv,batches=batches,observed=truth.tolist()))
        result[c]=folds
    write_json('scores.json',result)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        predictions=fit_weights()
        score(predictions)
