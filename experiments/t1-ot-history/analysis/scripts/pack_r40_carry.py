"""Materialize latest-stage proportions as equally weighted T1 prediction rows."""
import gzip
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from external_e925_composition_oracle import N_GROUPS, SEED, kernel_scores, SAVE as ORACLE
from external_e925_paired import DATA, DEST, OUT, TARGET, digest, log_normalize, originals
from external_e925_state_transition import SAVE as CONTINUOUS

ROOT = Path(__file__).resolve().parents[2]
SAVE = DEST.parent / 'r40_carry_integer'
BUDGET = 2000


def read(path):
    return json.loads(path.read_text())


def array(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def normalize_log(matrix):
    return log_normalize(np.expm1(array(matrix).astype(float)))


def row_indices(groups, latest):
    counts = np.bincount(groups, minlength=N_GROUPS)
    shares = latest * (counts > 0)
    shares /= shares.sum()
    exact = shares * BUDGET
    quotas = np.floor(exact).astype(int)
    order = np.argsort(-(exact - quotas), kind='stable')
    quotas[order[:BUDGET - quotas.sum()]] += 1
    rng = np.random.default_rng(SEED)
    rows = []
    for k in np.flatnonzero(quotas):
        pool = rng.permutation(np.flatnonzero(groups == k))
        rows.extend(np.resize(pool, quotas[k]))
    rows = rng.permutation(rows)
    assert np.array_equal(np.bincount(groups[rows], minlength=N_GROUPS), quotas)
    return rows, dict(before=counts.tolist(), latest=latest.tolist(), quotas=quotas.tolist(),
                      lost_mass=float(latest[counts == 0].sum()), distinct_parent_rows=len(np.unique(rows)))


def pack(name, values, genes, groups, latest):
    rows, stats = row_indices(groups, latest)
    path = SAVE / (name + '.h5ad')
    obs = pd.DataFrame(index=[f'prediction_{i}' for i in range(BUDGET)])
    output = ad.AnnData(X=values[rows], obs=obs, var=pd.DataFrame(index=genes))
    output.write_h5ad(path, compression='gzip', compression_opts=1)
    check = ad.read_h5ad(path)
    assert check.var_names.tolist() == list(genes) and check.var_names.is_unique
    assert check.obs_names.is_unique and not len(check.obs.columns) and check.shape==(BUDGET,len(genes))
    assert check.X.dtype == np.float32 and check.X.min() >= 0 and np.isfinite(check.X).all()
    for i in range(0, BUDGET, 128):
        chunk = check.X[i:i+128]
        assert np.array_equal(chunk, values[rows[i:i+128]])
        assert np.allclose(np.expm1(chunk.astype(float)).sum(1), 10000, rtol=1e-6)
    np.savez_compressed(SAVE / (name + '_indices.npz'), row=rows, parent_group=groups)
    return dict(**stats, file=path.name, shape=list(check.shape), sha256=digest(path))


def challenge():
    folder = DEST.parent / 'population_direction_round40'
    original = folder / 'neural_population_direction_E10.5.h5ad'
    source_hash = digest(original)
    assert source_hash == read(folder/'neural_population_direction_format.json')['sha256']
    spec = read(ROOT/'panels/index.json')['T1:val']
    genes = (ROOT/'panels'/spec['genes_file']).read_text().splitlines()
    base = ad.read_h5ad(original)
    assert base.var_names.tolist()==genes and spec['min_cells']<= BUDGET <=spec['max_cells']
    rng = np.random.default_rng(SEED)
    train = []
    inputs = {}
    for stage in ['E8.5', 'E9.5']:
        path = ROOT/f'data/raw/T1/{stage}_RNA.h5ad'
        inputs[stage] = digest(path)
        data = ad.read_h5ad(path)
        assert data.var_names.tolist() == genes
        train.append(normalize_log(data.X[rng.choice(data.n_obs,1500,replace=False)]))
    train = np.vstack(train)
    basis = PCA(20,svd_solver='randomized',random_state=SEED).fit(train)
    cluster = KMeans(N_GROUPS,n_init=10,random_state=SEED).fit(basis.transform(train))
    def labels(x):
        return np.concatenate([cluster.predict(basis.transform(normalize_log(x[i:i+256]))) for i in range(0,x.shape[0],256)])
    latest = np.bincount(labels(data.X),minlength=N_GROUPS)/data.n_obs
    return dict(**pack('r40_carry_E10.5',base.X,genes,labels(base.X),latest),
                parent_sha256=source_hash, training_inputs=inputs, panel_key=spec['key'])


def backtest():
    paths, hashes, _ = originals()
    frozen = read(CONTINUOUS/'freeze.json')
    assert hashes['r40']==frozen['r40_sha256'] and digest(CONTINUOUS/'weights.npz')==frozen['weights_sha256']
    groups = np.load(CONTINUOUS/'weights.npz')['groups']
    latest = np.array(frozen['stage_frequencies'][1])
    cols = np.load(OUT/'fit_indices.npz')['panel']
    names = np.array([g.split('|')[-1] for g in (DATA/'genes.txt').read_text().splitlines()])[cols]
    values = np.load(paths['r40'])
    return dict(**pack('backtest_E9.25',values,names,groups,latest),parent_sha256=hashes['r40'])


def score():
    baseline = read(CONTINUOUS/'scores.json')
    splits = np.load(ORACLE/'splits.npz')
    cols = np.load(OUT/'fit_indices.npz')['panel']
    ix = np.load(DEST/'original_indices.npz')['train_genes']
    external = np.load(DEST/'external_indices.npz')
    assert np.array_equal(ix,external['train_genes'])
    candidate = ad.read_h5ad(SAVE/'backtest_E9.25.h5ad')
    x = normalize_log(candidate.X[:,ix])
    saved = np.load(SAVE/'backtest_E9.25_indices.npz')
    groups, rows = saved['parent_group'], saved['row']
    # Size-matched, near-uniform comparator; original 512-row reference is reported too.
    even, remainder = divmod(BUDGET,len(groups))
    rng = np.random.default_rng(SEED)
    base_rows = np.r_[np.tile(np.arange(len(groups)),even),rng.permutation(len(groups))[:remainder]]
    parent = np.load(originals()[0]['r40'])
    base = normalize_log(parent[base_rows][:,ix])
    arms = {'integer':(x, {'equal':np.full(len(x),1/len(x))}),
            'matched':(base, {'equal':np.full(len(base),1/len(base))})}
    result = {}
    for cohort, prior in baseline.items():
        if cohort=='original':
            path=DATA/'E9.25.npz'
            counts=sparse.load_npz(path)[:,cols][:,ix]
        else:
            path=TARGET/'matrix.mtx.gz'
            with gzip.open(path,'rb') as handle:
                counts=mmread(handle,spmatrix=True).T.tocsr()[:,external['external_genes']]
        assert digest(path)==read(DEST/f'{cohort}_scores.json')['counts_sha256']
        folds=[]
        for i,old in enumerate(prior):
            truth=np.asarray(old['observed'])
            tv={m:float(np.abs(np.bincount(groups[ids],minlength=N_GROUPS)/len(ids)-truth).sum()/2)
                for m,ids in [('integer',rows),('matched',base_rows)]}
            tv.update({m:old['tv'][m] for m in ['uniform','carry']})
            batches=[]
            for selected,history in zip(splits[f'{cohort}_eval_{i}'].reshape(3,1536),old['batches'],strict=True):
                scores=kernel_scores(log_normalize(counts[selected].toarray()),arms)
                batches.append({**{m:v['equal']['mmd2'] for m,v in scores.items()},
                                **{m:history[m]['mmd2'] for m in ['carry','uniform']}})
            folds.append(dict(tv=tv,mmd2=batches))
        result[cohort]=folds
    return result


if __name__=='__main__':
    SAVE.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        manifest=dict(seed=SEED, script_sha256=digest(Path(__file__)), budget=BUDGET,
                      allocation='Largest remainders across supported groups, balanced copies within group, fixed permutation.',
                      official_candidate=challenge(), proxy=backtest())
        (SAVE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('Both H5AD files verified',flush=True)
        scores=score()
        (SAVE/'scores.json').write_text(json.dumps(scores,indent=2)+'\n')
        for cohort,folds in scores.items():
            print(cohort,{m:[np.mean([f['tv'][m] for f in folds]),np.mean([b[m] for f in folds for b in f['mmd2']])] for m in folds[0]['tv']})
