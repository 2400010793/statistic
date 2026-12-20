"""Paired, fixed-file score audit on both previously used E9.25 cohorts."""
import gzip
import json
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from external_e925_paired import DATA, DEST, OUT, TARGET, digest, log_normalize, originals
from pack_r40_carry import BUDGET, ORACLE, SAVE, SEED, normalize_log, read
from validate_population_state_residual import core, de_cache


def score_batch(arms, target, reference):
    up, down, dt, mu, chance = de_cache(target, reference)
    assert len(up) + len(down) and chance < 1 and np.std(dt) > 1e-12
    scores = {}
    for name, x in arms.items():
        change = core.pseudobulk(x) - mu
        overlap, _ = core._signed_overlap(change, up, down)
        de = (overlap - chance) / (1 - chance) if np.std(change) >= .01*np.std(dt) else 0.
        scores[name] = dict(de_score=float(de), de_direction=float(core.de_direction(x, target, reference)),
                            mmd_u=core.mmd_unbiased(x, target, seed=0),
                            variogram=core.variogram_score(x, target, seed=0),
                            energy=core.energy_distance(x, target, seed=0),
                            pb_rel_err=core.pb_rel_err(x, target))
    return dict(n_up=len(up), n_down=len(down), scores=scores)


def main():
    meta = read(SAVE/'manifest.json')
    paths, parent_hashes, _ = originals()
    for key in ['official_candidate', 'proxy']:
        assert digest(SAVE/meta[key]['file']) == meta[key]['sha256']
    assert meta['proxy']['parent_sha256'] == parent_hashes['r40']
    fit = np.load(OUT/'fit_indices.npz')
    original = np.load(DEST/'original_indices.npz')
    external = np.load(DEST/'external_indices.npz')
    genes, ref_rows = original['train_genes'], original['reference']
    assert np.array_equal(genes, external['train_genes']) and np.array_equal(ref_rows, external['reference'])
    assert not np.intersect1d(fit['source'], ref_rows).size
    ref_path = DATA/'E8.25.npz'
    assert digest(ref_path)==read(DEST/'original_scores.json')['reference_sha256']
    reference = log_normalize(sparse.load_npz(ref_path)[ref_rows][:,fit['panel']][:,genes].toarray())
    parent = np.load(paths['r40'])[:,genes]
    full, remainder = divmod(BUDGET,len(parent))
    matched = np.r_[np.tile(np.arange(len(parent)),full),np.random.default_rng(SEED).permutation(len(parent))[:remainder]]
    arms = dict(matched_r40=normalize_log(parent[matched]), carry=normalize_log(ad.read_h5ad(SAVE/meta['proxy']['file']).X[:,genes]))
    assert arms['matched_r40'].shape == arms['carry'].shape
    splits = np.load(ORACLE/'splits.npz')
    report = dict(candidate_hashes={k:meta[k]['sha256'] for k in ['official_candidate','proxy']},
                  script_sha256=digest(Path(__file__)), splits_sha256=digest(ORACLE/'splits.npz'),
                  scorer_sha256=digest(Path(core.__file__)),reference_n=len(reference),n_genes=len(genes),
                  control='Same 2000-row near-uniform R40 control as pack_r40_carry; score file without any refit.',
                  scoring_seed=0,cohorts={})
    for cohort in ['original','external']:
        if cohort=='original':
            path = DATA/'E9.25.npz'
            counts = sparse.load_npz(path)[:,fit['panel']][:,genes]
        else:
            path = TARGET/'matrix.mtx.gz'
            with gzip.open(path,'rb') as f:
                counts = mmread(f,spmatrix=True).T.tocsr()[:,external['external_genes']]
        assert digest(path)==read(DEST/f'{cohort}_scores.json')['counts_sha256']
        indices = np.vstack([splits[f'{cohort}_eval_{i}'].reshape(3,1536) for i in range(2)])
        assert np.unique(indices).size==indices.size
        batches = []
        for n,ids in enumerate(indices,1):
            batches.append(score_batch(arms, log_normalize(counts[ids].toarray()), reference))
            print(cohort,n,flush=True)
        values = {}
        for k in batches[0]['scores']['carry']:
            pair = np.array([[b['scores'][a][k] for a in arms] for b in batches])
            assert np.isfinite(pair).all()
            delta = pair[:,1]-pair[:,0]
            better = delta>0 if k in ['de_score','de_direction'] else delta<0
            values[k] = dict(matched_r40=pair[:,0].mean(), carry=pair[:,1].mean(), change=delta.mean(),
                             better_batches=int(better.sum()), ties=int(np.sum(delta==0)))
        report['cohorts'][cohort]=dict(batches=batches,summary=values)
    (SAVE/'paired_metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v['summary'] for k,v in report['cohorts'].items()},indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
