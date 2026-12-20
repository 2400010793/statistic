"""Describe backbone/axis forecast changes; never infer E10.5 accuracy."""
from pathlib import Path
import json,hashlib
import numpy as np
import joblib,anndata as ad

ROOT=Path(__file__).resolve().parents[2];R=ROOT/'analysis/results';OUT=R/'protected_neural_round35'
V=joblib.load(R/'architecture_round4/fitted_neural_flow.joblib')['pca_components'];G=np.linalg.inv(V@V.T)
files={'best':R/'decoder_round6/neural_ot_decode_E10.5.h5ad','A':R/'guarded_distribution_round33/noise_guarded_mmd_E10.5.h5ad','B':R/'shared_gene_axis_round34/guarded_gene_axis_mmd_E10.5.h5ad'}
arr={k:ad.read_h5ad(v,backed='r') for k,v in files.items()};axes=joblib.load(R/'shared_gene_axis_round34/candidate_axis_fits.joblib');par=np.load(R/'shared_gene_axis_round34/forecast_parameters.npz');raw=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad',backed='r');labels=raw.obs['celltype'].astype(str).to_numpy()[par['source_indices']];rows=[]
for c,fit in axes.items():
    ix=np.flatnonzero(labels==c);val={k:np.asarray(a.X[ix]).astype(float) for k,a in arr.items()};z={k:x@V.T for k,x in val.items()};d=fit['history'];fraction=float((V@d)@G@(V@d)/(d@d));rec={'celltype':c,'n':len(ix),'historical_mean_energy_in_PCA20':fraction}
    for name,a,b in [('A_vs_best','A','best'),('B_vs_A','B','A'),('B_vs_best','B','best')]:
        diff=val[a]-val[b];dz=z[a]-z[b];mu=dz.mean(0)
        rec[name]={'expression_diff_norm':float(np.linalg.norm(diff)),'PCA_diff_norm':float(np.linalg.norm(dz)),'fraction_difference_energy_in_PCA':float(np.einsum('ni,ij,nj->',dz,G,dz)/np.sum(diff*diff)),'PCA_mean_shift_norm':float(np.linalg.norm(mu)),'PCA_centered_difference_norm':float(np.linalg.norm(dz-mu))}
    rows.append(rec)
result={'scope':'Descriptive audit of saved forecasts and released-stage means, not E10.5 error attribution. Stage-mean energy fractions are not total expression variance explained.',
        'rows':rows,'mean_historical_energy_fraction_in_PCA20':float(np.mean([r['historical_mean_energy_in_PCA20'] for r in rows])),
        'A_vs_best_PCA_difference_norm':float(np.sqrt(sum(r['A_vs_best']['PCA_diff_norm']**2 for r in rows))),
        'B_vs_A_PCA_difference_norm':float(np.sqrt(sum(r['B_vs_A']['PCA_diff_norm']**2 for r in rows))),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'data_and_forecast_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
