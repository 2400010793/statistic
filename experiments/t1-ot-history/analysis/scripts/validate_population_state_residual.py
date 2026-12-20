"""Pooled, all-type historical validation of frozen and state-dependent heads."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, time
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
import anndata as ad
import joblib
from residual_axis_core import decode
from protected_residual_decoder import protected_decode
from state_residual_core import fit_state_head, flow

ROOT = Path(__file__).resolve().parents[2]; R = ROOT / 'analysis/results'
OUT = R / 'population_state_round38'; OUT.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location('core', ROOT / 'veckit/common/core_metrics.py')
core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
METHODS = ['copy_source', 'original', 'expanded50', 'state_adaptive']
PLAN = {
    'scope': 'Five reused cell splits of E8.5 -> E9.5, all observed types; not independent embryos or future validation. No API.',
    'sampling': '1024 source and1536 target cells, without replacement. Largest-remainder stratification approximates each held-out stage composition separately. Neither future composition nor target labels used to predict.',
    'model': 'Original neural flow, training-only donors and expanded50 protection are frozen. New scalar ridge head predicts relative residual-axis velocity from latent cell state. Pseudo labels use training-only entropic OT, centered bounded variation around type mean. Fixed ridge penalty1, speed range0.5..1.5, training-support radius shrinks extrapolation to constant speed.',
    'controls': 'Copy source; original neural decoder; constant expanded50; state-adaptive expanded50. Early-only types copied unchanged in all three modeled arms, late-only types remain an acknowledged coverage limitation.',
    'evaluation': 'Pooled public DE ranking/direction, target-only randomized PCA30 multi-kernel unbiased MMD, public variogram and energy with fixed common samples; secondary shared-type pooled panel. Public raw metrics, not official skills. DE p-values computed in gene chunks with global BH.',
    'gates': 'State vs constant: pooled DE increase >=0.01 on average and at least4/5 fold wins, MMD/variogram/mean error <=1.01x, direction loss <=0.005. Also must beat original pooled DE. Failure means no submission recommendation.',
    'limits': ['OT pairs are synthetic, not observed lineage.', 'New head fits derived training labels, not a future clock.', 'Positive support and source composition remain fixed.', 'No coefficient sweep or manual type exclusions.']}
plan_path = OUT / 'experiment_plan.json'
if plan_path.exists():
    assert json.loads(plan_path.read_text()) == PLAN
else:
    plan_path.write_text(json.dumps(PLAN, indent=2) + '\n')

def stratified(indices, labels, size, rng):
    types, counts = np.unique(labels[indices], return_counts=True)
    exact = counts * min(size, len(indices)) / len(indices)
    alloc = np.floor(exact).astype(int)
    order = np.argsort(-(exact - alloc), kind='stable')
    alloc[order[:min(size, len(indices)) - alloc.sum()]] += 1
    return np.sort(np.concatenate([rng.choice(indices[labels[indices] == c], n, replace=False) for c, n in zip(types, alloc)]))

def de_cache(truth, ref):
    p = np.concatenate([mannwhitneyu(truth[:, i:i+256], ref[:, i:i+256], axis=0, alternative='two-sided').pvalue for i in range(0, ref.shape[1], 256)])
    p = np.nan_to_num(p, nan=1.); order = np.argsort(p)
    below = p[order] <= .05 * np.arange(1, len(p)+1) / len(p)
    n = int(np.flatnonzero(below)[-1] + 1) if below.any() else 0
    dt = core.pseudobulk(truth) - core.pseudobulk(ref)
    sig = order[:n]; sig = sig[abs(dt[sig]) >= .25]
    up, down = sig[dt[sig] > 0], sig[dt[sig] < 0]
    mu = core.pseudobulk(ref)
    chance = max(core._signed_overlap(mu, up, down)[0], core._signed_overlap(-mu, up, down)[0])
    return up, down, dt, mu, chance

def evaluate(predictions, truth, ref, seed):
    up, down, dt, mu, chance = de_cache(truth, ref)
    pca = PCA(n_components=30, svd_solver='randomized', random_state=0).fit(truth)
    zt = pca.transform(truth); dtt = cdist(zt, zt, 'sqeuclidean')
    gamma = 1 / (np.median(dtt[dtt > 0]) + 1e-9)
    out = {}
    for name, pred in predictions.items():
        dp = core.pseudobulk(pred) - mu
        raw = core._signed_overlap(dp, up, down)[0]
        de = (raw-chance)/(1-chance) if chance < 1 else float('nan')
        if np.std(dp) < .01 * np.std(dt): de = 0.
        z = pca.transform(pred); dpp = cdist(z, z, 'sqeuclidean'); dpt = cdist(z, zt, 'sqeuclidean')
        vals = []
        for s in [.25, .5, 1., 2., 4.]:
            aa = np.exp(-gamma*s*dpp); bb = np.exp(-gamma*s*dtt)
            np.fill_diagonal(aa, 0); np.fill_diagonal(bb, 0)
            vals.append(aa.sum()/(len(z)*(len(z)-1)) + bb.sum()/(len(zt)*(len(zt)-1)) - 2*np.exp(-gamma*s*dpt).mean())
        out[name] = {'de_score': float(de), 'direction': float(core.de_direction(pred, truth, ref)),
                     'mmd': float(np.mean(vals)), 'variogram': float(core.variogram_score(pred, truth, n_cells=1024, seed=seed)),
                     'energy': float(core.energy_distance(pred, truth, n=512, seed=seed)),
                     'mean_rmse': float(np.sqrt(np.mean((core.pseudobulk(pred)-core.pseudobulk(truth))**2))),
                     'n_de_up': len(up), 'n_de_down': len(down)}
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--folds', type=int, nargs='+', default=list(range(5))); args = ap.parse_args()
    data = [ad.read_h5ad(ROOT / f'data/raw/T1/{s}_RNA.h5ad') for s in ['E8.5', 'E9.5']]
    X = [sp.csr_matrix(a.X) for a in data]; labels = [a.obs['celltype'].astype(str).to_numpy() for a in data]
    del data
    split = np.load(R / 'validation_round11/split_indices.npz')
    for fold in args.folds:
        if (OUT / f'fold{fold}_results.json').exists(): continue
        start = time.monotonic(); rng = np.random.default_rng(2026111800 + fold)
        train = [split[f'outer{fold}_stage{s}_train'] for s in range(2)]
        check = [split[f'outer{fold}_stage{s}_check'] for s in range(2)]
        source_idx, target_idx = [stratified(check[s], labels[s], n, rng) for s, n in enumerate([1024, 1536])]
        for s, ix in enumerate([source_idx, target_idx]): assert not len(np.intersect1d(ix, train[s]))
        model = joblib.load(R / f'neural_validation_round16/fold{fold}_neural_flow.joblib')
        axes = joblib.load(R / f'expanded_protection_round36/fold{fold}_heads.joblib')
        Q = joblib.load(R / f'expanded_protection_round36/fold{fold}_protection.joblib')['basis']
        V = model['pca_components']; z0 = np.asarray(X[0] @ V.T)
        ref, truth = X[0][source_idx].toarray(), X[1][target_idx].toarray()
        preds = {m: ref.copy() for m in METHODS}; heads = {}; audit = []; integrals = np.ones(len(ref)); donor_ids = source_idx.copy()
        for c in model['types']:
            pair = model['pairs'][c]; ei, li = pair['early_indices'], pair['late_indices']
            assert np.isin(ei, train[0]).all() and np.isin(li, train[1]).all()
            head = fit_state_head(X[0][ei], X[1][li], V, axes[c]); heads[c] = head
            ix = np.flatnonzero(labels[0][source_idx] == c)
            if not len(ix): continue
            pos, duration = flow(model, z0[source_idx[ix]], c, head, 1.)
            integrals[ix] = duration
            available = train[0][labels[0][train[0]] == c]
            distance = cdist(pos, z0[available], 'sqeuclidean'); near = np.argsort(distance, axis=1)[:, :5]
            donors = []
            for row, nb in enumerate(near):
                dd = distance[row, nb]; temp = max(float(np.median(dd)), 1e-8)
                prob = np.exp(-(dd-dd.min())/temp); prob /= prob.sum()
                donors.append(available[rng.choice(nb, p=prob)])
            donors = np.asarray(donors); donor_ids[ix] = donors
            raw = X[0][donors].toarray(); residual = (pos-z0[donors]) @ V
            gain = np.exp(np.clip(.5*residual/(raw+.25), -np.log(2), np.log(2)))
            anchor = (raw*gain).astype(float); counts = np.expm1(anchor); counts *= 10000/counts.sum(1, keepdims=True)
            anchor = np.log1p(counts).astype(np.float32)
            base = np.stack([decode(a, t, V)[0] for a, t in zip(anchor, pos)])
            preds['original'][ix] = base
            axis = axes[c]; sc = ref[ix] @ axis['axis']
            for name, dur in [('expanded50', np.ones(len(ix))), ('state_adaptive', duration)]:
                result = [protected_decode(b, Q, axis['axis'], target) for b, target in zip(base, sc + dur*axis['length'])]
                pred = np.stack([o[0] for o in result]); preds[name][ix] = pred
                err = float(np.max(abs((pred.astype(float)-base) @ Q.T)))
                assert err <= 1e-5 and np.array_equal(pred > 0, base > 0)
                assert np.allclose(np.expm1(pred.astype(float)).sum(1), 10000, rtol=1e-6)
                audit.append({'type': c, 'method': name, 'n': len(ix), 'accepted': sum(d['accepted'] for _, d in result),
                              'converged': sum(d['converged'] for _, d in result), 'protected_error': err,
                              'speed_min': float(duration.min()), 'speed_mean': float(duration.mean()), 'speed_max': float(duration.max())})
            print(json.dumps({'fold': fold, 'type': c, 'n': len(ix), 'elapsed': round(time.monotonic()-start)}), flush=True)
        joblib.dump(heads, OUT / f'fold{fold}_heads.joblib', compress=3)
        np.savez_compressed(OUT / f'fold{fold}_predictions.npz', **preds, source_indices=source_idx, target_indices=target_idx, donor_indices=donor_ids, integrated_speed=integrals)
        full = evaluate(preds, truth, ref, 2026111900+fold)
        es = np.isin(labels[0][source_idx], model['types']); ls = np.isin(labels[1][target_idx], model['types'])
        shared = evaluate({m:p[es] for m,p in preds.items()}, truth[ls], ref[es], 2026111900+fold)
        report = {'fold': fold, 'all_types': full, 'shared_types': shared, 'audit': audit,
                  'source_shared_fraction': float(es.mean()), 'target_shared_fraction': float(ls.mean()),
                  'prediction_sha256': {m:hashlib.sha256(p.tobytes()).hexdigest() for m,p in preds.items()},
                  'elapsed': time.monotonic()-start}
        (OUT / f'fold{fold}_results.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({'fold': fold, 'all_types': full}), flush=True)

if __name__ == '__main__': main()
