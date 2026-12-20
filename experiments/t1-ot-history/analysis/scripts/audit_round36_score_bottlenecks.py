"""Post-score descriptive audit; no target data, fitting or submission."""
from pathlib import Path
import json
import numpy as np
import anndata as ad
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / 'analysis/results'
OUT = R / 'score_diagnosis_round37'
OUT.mkdir(exist_ok=True)
old = ad.read_h5ad(R / 'decoder_round6/neural_ot_decode_E10.5.h5ad')
new = ad.read_h5ad(R / 'expanded_protection_round36/neural_expanded_protected_axis_E10.5.h5ad')
late = ad.read_h5ad(ROOT / 'data/raw/T1/E9.5_RNA.h5ad', backed='r')
assert old.var_names.equals(new.var_names) and old.var_names.equals(late.var_names)
par = np.load(R / 'expanded_protection_round36/forecast_parameters.npz')
labels = late.obs['celltype'].astype(str).to_numpy()[par['source_indices']]
ref = np.zeros(old.n_vars)
for start in range(0, late.n_obs, 1024):
    ref += np.asarray(late.X[start:start+1024].sum(axis=0)).ravel()
ref /= late.n_obs
late.file.close()
before = old.X.mean(axis=0, dtype=np.float64) - ref
after = new.X.mean(axis=0, dtype=np.float64) - ref
delta = after - before
rows = []
for c in sorted(set(labels)):
    ix = labels == c
    d = new.X[ix].mean(axis=0, dtype=np.float64) - old.X[ix].mean(axis=0, dtype=np.float64)
    rows.append({'celltype': c, 'n_output': int(ix.sum()),
                 'changed_rows': int(np.any(new.X[ix] != old.X[ix], axis=1).sum()),
                 'weighted_mean_change_norm': float(np.linalg.norm(d) * ix.mean())})
overlaps = {}
for k in [100, 500, 1000]:
    overlaps[str(k)] = {name: len(set(np.argsort(before)[sl]) & set(np.argsort(after)[sl])) / k
                       for name, sl in [('up', slice(-k, None)), ('down', slice(None, k))]}
report = {
    'scope': 'Post-score exploratory diagnostics relative to full released E9.5. No E10.5 truth, no correctness inferred from gene rank changes. K values are descriptive only, not official unknown DE-set sizes.',
    'changed_rows': int(np.any(new.X != old.X, axis=1).sum()),
    'total_rows': old.n_obs,
    'identical_positive_support': bool(np.array_equal(new.X > 0, old.X > 0)),
    'mean_change_rank_correlation': float(spearmanr(before, after).statistic),
    'correction_norm_over_old_predicted_change': float(np.linalg.norm(delta) / np.linalg.norm(before)),
    'top_k_overlap': overlaps,
    'by_source_type': rows,
    'largest_mean_corrections': [{'gene': str(old.var_names[i]), 'old_change': float(before[i]),
                                 'new_change': float(after[i]), 'correction': float(delta[i])}
                                for i in np.argsort(abs(delta))[-20:][::-1]],
    'interpretation_limits': [
        'Source labels are provenance, not inferred future cell identities.',
        'Identical positive support fixes gene detection rates between these two predictions, not between prediction and original E9.5.',
        'Public score_h5ad.score_t1 and T1.metrics_v2 evaluate pooled expression. Recent local validations average within-type scores, which is not algebraically equivalent.',
        'Current aggregate feedback cannot identify the causal source of the DE decrease.'
    ]
}
(OUT / 'forecast_diagnostic.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({k: v for k, v in report.items() if k not in ['largest_mean_corrections', 'by_source_type']}, ensure_ascii=False, indent=2))
