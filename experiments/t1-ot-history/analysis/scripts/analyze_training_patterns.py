"""Descriptive, training-only patterns; cell resampling is NOT temporal validation."""
from pathlib import Path
import json
import hashlib
import h5py
import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analysis/results/data_patterns'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261115
REPEATS = 10
rng = np.random.default_rng(SEED)
stages = ['E8.5', 'E9.5']
data = {}

def quantiles(x):
    return dict(zip(['p05', 'p25', 'median', 'p75', 'p95'], np.quantile(x, [.05, .25, .5, .75, .95]).tolist()))

def cosine(a, b):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den else None

for stage in stages:
    print('Reading ' + stage, flush=True)
    with h5py.File(ROOT / 'data/raw/T1' / f'{stage}_RNA.h5ad') as f:
        g = f['X']
        X = sp.csc_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=g.attrs['shape']).tocsr()
        cats = f['obs/celltype/categories'].asstr()[:].tolist()
        codes = f['obs/celltype/codes'][:]
        genes = f['var/_index'].asstr()[:]
    X.eliminate_zeros()
    n, p = X.shape
    counts = np.bincount(codes, minlength=len(cats))
    group = sp.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(len(cats), n))
    mean = (group @ X).toarray() / counts[:, None]
    # Reuse sparse storage, restoring values before subsequent calculations.
    values = X.data
    X.data = np.ones_like(values)
    detection = (group @ X).toarray() / counts[:, None]
    X.data = values
    detected = np.diff(X.indptr)
    logsum = np.asarray(X.sum(axis=1)).ravel()
    # Supplied scale is log1p; this is a scale diagnostic, not raw UMI depth.
    X.data = np.expm1(values)
    inverse_sum = np.asarray(X.sum(axis=1)).ravel()
    X.data = values
    groups = [np.flatnonzero(codes == k) for k in range(len(cats))]
    splitmeans = []
    for repeat in range(REPEATS):
        row = np.empty(n, dtype=int)
        for k, ix in enumerate(groups):
            order = rng.permutation(ix)
            cut = len(order) // 2
            row[order[:cut]] = 2*k
            row[order[cut:]] = 2*k+1
        sizes = np.bincount(row, minlength=2*len(cats))
        weights = sp.csr_matrix((1. / sizes[row], (row, np.arange(n))), shape=(2*len(cats), n))
        splitmeans.append((weights @ X).toarray().reshape(len(cats), 2, p))
    qc = {'n_cells': n, 'n_genes': p, 'zero_fraction': 1 - X.nnz / (n*p),
          'detected_genes': quantiles(detected), 'sum_log_expression': quantiles(logsum),
          'sum_expm1_expression': quantiles(inverse_sum),
          'by_type': {c: {'n': int(counts[k]), 'detected_genes': quantiles(detected[ix]),
                          'sum_log_expression': quantiles(logsum[ix])} for k, (c, ix) in enumerate(zip(cats, groups))}}
    data[stage] = dict(cats=cats, counts=counts, mean=mean, detection=detection,
                       splits=np.array(splitmeans), qc=qc, detected=detected, logsum=logsum)
    del X, group, weights, values
    print('Summarized ' + stage, flush=True)

early, late = [data[s] for s in stages]
shared = sorted(set(early['cats']) & set(late['cats']))
ie = [early['cats'].index(c) for c in shared]
il = [late['cats'].index(c) for c in shared]
m0, m1 = early['mean'][ie], late['mean'][il]
p0, p1 = early['detection'][ie], late['detection'][il]
delta = m1-m0
positive0 = np.divide(m0, p0, out=np.zeros_like(m0), where=p0 > 0)
positive1 = np.divide(m1, p1, out=np.zeros_like(m1), where=p1 > 0)
detect_component = (p1-p0)*(positive1+positive0)/2
positive_component = (positive1-positive0)*(p1+p0)/2
assert np.allclose(delta, detect_component+positive_component)

records = []
for k, c in enumerate(shared):
    # Mask is descriptive and chosen on full training data, not a held-out test.
    active = (p0[k]+p1[k])/2 >= .05
    comparable = (p0[k] >= .01) & (p1[k] >= .01)
    a = late['splits'][:, il[k], 0] - early['splits'][:, ie[k], 0]
    b = late['splits'][:, il[k], 1] - early['splits'][:, ie[k], 1]
    correlations = [float(np.corrcoef(x[active], y[active])[0, 1]) for x, y in zip(a, b)]
    cosines = [cosine(x[active], y[active]) for x, y in zip(a, b)]
    strong = active & (np.abs(delta[k]) >= .1)
    agreement = [float(np.mean(np.sign(x[strong]) == np.sign(y[strong]))) if strong.any() else None for x,y in zip(a,b)]
    d = delta[k, comparable]
    denom = float(d @ d)
    top = np.argsort(np.abs(delta[k]))[-15:][::-1]
    records.append({'celltype': c, 'n_early': int(early['counts'][ie[k]]), 'n_late': int(late['counts'][il[k]]),
        'fraction_early': float(early['counts'][ie[k]]/sum(early['counts'])),
        'fraction_late': float(late['counts'][il[k]]/sum(late['counts'])),
        'rms_mean_change_all_genes': float(np.sqrt(np.mean(delta[k]**2))),
        'active_genes': int(active.sum()), 'strong_change_genes': int(strong.sum()),
        'split_delta_correlation': quantiles(correlations), 'split_delta_cosine': quantiles(cosines),
        'split_strong_direction_agreement': quantiles(agreement) if strong.any() else None,
        'decomposition_comparable_genes': int(comparable.sum()),
        'detection_projection_share': float(detect_component[k, comparable] @ d / denom),
        'positive_level_projection_share': float(positive_component[k, comparable] @ d / denom),
        'decomposition_covered_squared_change': float(denom / (delta[k] @ delta[k])),
        'top_genes': [{'gene': str(genes[j]), 'delta_mean': float(delta[k,j]),
                       'detection_early': float(p0[k,j]), 'detection_late': float(p1[k,j]),
                       'positive_mean_early': float(positive0[k,j]), 'positive_mean_late': float(positive1[k,j])} for j in top]})

# Exact symmetric decomposition for the subset with matching type names only.
w0 = early['counts'][ie] / early['counts'][ie].sum()
w1 = late['counts'][il] / late['counts'][il].sum()
composition = (w1-w0) @ ((m1+m0)/2)
within = ((w1+w0)/2) @ (m1-m0)
total = w1 @ m1 - w0 @ m0
assert np.allclose(total, composition+within)
denom = total @ total
comp_result = {'scope': 'Shared names only; proportions renormalized within these 11 types.',
    'early_shared_fraction': float(early['counts'][ie].sum()/early['counts'].sum()),
    'late_shared_fraction': float(late['counts'][il].sum()/late['counts'].sum()),
    'composition_projection_share': float(composition @ total / denom),
    'within_type_projection_share': float(within @ total / denom),
    'composition_within_cosine': cosine(composition, within),
    'rms_total': float(np.sqrt(np.mean(total**2))),
    'rms_composition': float(np.sqrt(np.mean(composition**2))),
    'rms_within': float(np.sqrt(np.mean(within**2)))}

result = {'seed': SEED, 'scope': 'E8.5 and E9.5 only; no API calls or new models.',
    'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'methods': {'split_repeats': REPEATS, 'active_gene_rule': 'average detection probability >= 0.05',
        'strong_change_rule': 'active and absolute supplied-scale mean difference >= 0.1',
        'decomposition_rule': 'detection >= 0.01 in both stages; mean = detection * positive-cell mean',
        'projection_share': 'component dot total_change / squared_norm(total_change); additive attribution, not independent variance explained'},
    'limitations': ['Two timepoints cannot establish persistence, linearity, or acceleration of a trend.',
        'Cell splits quantify sampling stability conditional on these data, not embryo-level uncertainty or temporal predictive accuracy.',
        'Celltype names are not harmonized; matching names do not guarantee matching subtypes.',
        'No embryo, batch, sex, raw-depth metadata: biological and technical changes cannot be separated.',
        'Zero means unobserved expression, not proof a gene is biologically off.',
        'This EDA follows four validation submissions; subsequent choices are adaptive, not preregistered.'],
    'qc': {s: data[s]['qc'] for s in stages}, 'shared_types': records, 'composition_decomposition': comp_result}
(OUT / 'training_patterns.json').write_text(json.dumps(result, indent=2)+'\n')
np.savez_compressed(OUT / 'gene_patterns.npz', genes=genes.astype(str), shared_types=np.array(shared),
    mean_early=m0, mean_late=m1, detection_early=p0, detection_late=p1,
    detection_component=detect_component, positive_level_component=positive_component,
    composition_component=composition, within_type_component=within)

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, key, label in zip(axs, ['detected', 'logsum'], ['Detected genes per cell', 'Sum of supplied log expression']):
    ax.boxplot([data[s][key] for s in stages], tick_labels=stages, showfliers=False, widths=.5)
    ax.set_ylabel(label)
fig.suptitle('Training data: cell-level distributions (not raw UMI depth)')
fig.tight_layout(); fig.savefig(OUT/'cell_distributions.png', dpi=180); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
y = np.arange(len(shared))
med = np.array([r['split_delta_correlation']['median'] for r in records])
lo = np.array([r['split_delta_correlation']['p05'] for r in records])
hi = np.array([r['split_delta_correlation']['p95'] for r in records])
axs[0].errorbar(med, y, xerr=[med-lo, hi-med], fmt='o', capsize=3)
axs[0].set(yticks=y, yticklabels=[f"{r['celltype']} ({r['n_early']}/{r['n_late']})" for r in records],
           xlabel='Correlation of two disjoint-half change estimates', xlim=(0, 1.02), title='How stable is the observed mean change?')
share = np.array([r['detection_projection_share'] for r in records])
axs[1].barh(y, share, label='Detection-frequency component')
axs[1].barh(y, 1-share, left=share, label='Positive-expression component')
axs[1].set(xlabel='Projection share of mean change', xlim=(0,1), title='What contributes to mean changes?')
axs[1].legend(loc='lower center', bbox_to_anchor=(.5, 1.08), fontsize=8)
fig.text(.5, .01, '10 repeated random half-splits; whiskers = 5th–95th percentiles, not confidence intervals. Counts: E8.5/E9.5.', ha='center', fontsize=8)
fig.tight_layout(rect=(0,.04,1,.97)); fig.savefig(OUT/'stability_and_detection.png', dpi=180); plt.close(fig)

# Show a few actual distributions through detection and conditional-positive means.
selected = [g for g in ['Ttn', 'Myh6', 'Myl7', 'Ptn', 'Xist', 'Prtg', 'Unc5c', 'Twist1'] if g in genes]
ix = [list(genes).index(g) for g in selected]
fig, axs = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
for ax, matrix, title, label in [(axs[0], (p1-p0)[:,ix]*100, 'Change in fraction of cells with observed expression', 'Percentage points'),
    (axs[1], (positive1-positive0)[:,ix], 'Change in mean among positive cells', 'Supplied log-expression scale')]:
    if ax is axs[1]:
        matrix = np.ma.masked_where((p0[:,ix] < .01) | (p1[:,ix] < .01), matrix)
    lim = np.max(np.abs(matrix))
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#dddddd')
    im = ax.imshow(matrix, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
    ax.set(yticks=y, yticklabels=shared, xticks=np.arange(len(ix)), xticklabels=selected, title=title)
    ax.tick_params(axis='x', rotation=45)
    fig.colorbar(im, ax=ax, shrink=.75, label=label)
fig.suptitle('Training-only selected genes; gray: detection below 1% in either stage', y=1.01)
fig.tight_layout(); fig.savefig(OUT/'gene_change_components.png', dpi=180, bbox_inches='tight'); plt.close(fig)
print(json.dumps({'composition': comp_result, 'types': [{k:r[k] for k in ['celltype','n_early','n_late','split_delta_correlation','detection_projection_share']} for r in records],
                  'qc': {s: {k:v for k,v in data[s]['qc'].items() if k!='by_type'} for s in stages}}, indent=2), flush=True)
