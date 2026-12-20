"""Cross-fit target state proportions and measure the effect of weighting only."""
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmread
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from external_e925_paired import DATA, DEST, OUT, TARGET, digest, log_normalize, originals

SAVE = DEST.parent/'external_e925_composition_oracle'
SEED = 20261122
N_GROUPS = 12


def label_counts(matrix, model, cluster):
    batches = []
    for i in range(0,matrix.shape[0],512):
        x = log_normalize(matrix[i:i+512].toarray())
        batches.append(cluster.predict(model.transform(x)))
    return np.concatenate(batches)


def kernel_scores(y, arms):
    pca = PCA(n_components=30, svd_solver='randomized', random_state=0).fit(y)
    z = pca.transform(y)
    distances = cdist(z,z,'sqeuclidean')
    bandwidth = np.median(distances[distances>0])+1e-9
    scales = (.25,.5,1.,2.,4.)
    def kernel(squared):
        return sum(np.exp(-s*squared/bandwidth) for s in scales)/len(scales)
    yy = kernel(distances)
    ty = yy.mean()
    uy = (yy.sum()-np.trace(yy))/(len(yy)*(len(yy)-1))
    result = {}
    for name,(x,weights) in arms.items():
        xp = pca.transform(x)
        xx = kernel(cdist(xp,xp,'sqeuclidean'))
        xy = kernel(cdist(xp,z,'sqeuclidean')).mean(1)
        group = {}
        for mode,w in weights.items():
            pred = w@xx@w
            cross = 2*(w@xy)
            squared = w@w
            group[mode] = dict(mmd2=float(pred+ty-cross),
                diagonal_corrected=float((pred-squared)/(1-squared)+uy-cross))
        result[name]=group
    return result


def run():
    paths,hashes,plan = originals()
    fit = np.load(OUT/'fit_indices.npz')
    indices = np.load(DEST/'external_indices.npz')
    train_ix,target_ix = indices['train_genes'],indices['external_genes']
    old_ix = np.load(DEST/'original_indices.npz')
    assert np.array_equal(train_ix,old_ix['train_genes'])
    rng = np.random.default_rng(SEED)
    train = []
    for stage in plan['stages']:
        x = sparse.load_npz(DATA/f'{stage}.npz')[:,fit['panel']][:,train_ix]
        ix = rng.choice(x.shape[0],1500,replace=False)
        train.append(log_normalize(x[ix].toarray()))
    train = np.vstack(train)
    basis = PCA(20,svd_solver='randomized',random_state=SEED).fit(train)
    clusters = KMeans(N_GROUPS,n_init=10,random_state=SEED).fit(basis.transform(train))
    del train
    forecasts = {}
    for name in ['r40','neural']:
        x = log_normalize(np.expm1(np.load(paths[name])[:,train_ix].astype(float)))
        g = clusters.predict(basis.transform(x))
        forecasts[name] = (x,g,np.bincount(g,minlength=N_GROUPS))
    records = {}
    stored = {}
    for cohort in ['original','external']:
        prior = json.loads((DEST/f'{cohort}_scores.json').read_text())
        if cohort=='original':
            path = DATA/'E9.25.npz'
            counts = sparse.load_npz(path)[:,fit['panel']][:,train_ix]
        else:
            path = TARGET/'matrix.mtx.gz'
            with gzip.open(path,'rb') as handle:
                counts = mmread(handle,spmatrix=True).T.tocsr()[:,target_ix]
        assert digest(path)==prior['counts_sha256']
        eligible = np.flatnonzero(np.asarray(counts.sum(1)).ravel()>0)
        labels = label_counts(counts[eligible],basis,clusters)
        halves = np.array_split(np.random.default_rng(SEED).permutation(len(eligible)),2)
        assert not np.intersect1d(*halves).size
        folds = []
        for fold in range(2):
            cal,score = halves[fold],halves[1-fold]
            estimate = np.bincount(labels[cal],minlength=N_GROUPS)/len(cal)
            observed = np.bincount(labels[score],minlength=N_GROUPS)/len(score)
            arms,stats={},{}
            for name,(x,g,n) in forecasts.items():
                available=n>0
                share=estimate*available
                share/=share.sum()
                w=share[g]/n[g]
                u=np.full(len(g),1/len(g))
                assert np.isclose(w.sum(),1) and np.allclose(np.bincount(g,weights=w,minlength=N_GROUPS),share)
                arms[name]=(x,dict(uniform=u,reweighted=w))
                stats[name]=dict(n=n.tolist(), effective_size=1/(w@w),
                    missing_mass=observed[~available].sum(),missing_ids=np.flatnonzero((observed>0)&~available).tolist(),
                    calibrated_missing_mass=estimate[~available].sum(),
                    tv_before=float(np.abs(n/len(g)-observed).sum()/2),tv_after=float(np.abs(share-observed).sum()/2),
                    max_weight=float(w.max()))
            batches=[]
            for sample in score[:4608].reshape(3,1536):
                batches.append(kernel_scores(log_normalize(counts[eligible[sample]].toarray()),arms))
            stored[f'{cohort}_cal_{fold}']=eligible[cal]
            stored[f'{cohort}_eval_{fold}']=eligible[score[:4608]]
            folds.append(dict(cal_n=len(cal),eval_half_n=len(score),cal_shares=estimate.tolist(),
                              eval_shares=observed.tolist(),states=stats,batches=batches))
        records[cohort]=folds
        print('scored',cohort,flush=True)
    np.savez_compressed(SAVE/'splits.npz',**stored)
    result=dict(protocol_sha256=digest(SAVE/'protocol.txt'),script_sha256=digest(Path(__file__)),
                prediction_hashes={k:hashes[k] for k in forecasts},genes=len(train_ix),cohorts=records)
    (SAVE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        run()
