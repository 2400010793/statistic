"""Preserve official-best realized PCA states while adding reliable gene detail."""
from pathlib import Path
import json,hashlib
import numpy as np
import anndata as ad
import joblib
from protected_residual_decoder import protected_decode

ROOT=Path(__file__).resolve().parents[2];R=ROOT/'analysis/results';OUT=R/'protected_neural_round35';NAME='neural_protected_gene_axis'
def read(p):return json.loads(p.read_text())
assert read(OUT/'validation_results.json')['protected_gate_passed']
assert all(read(OUT/f'{m}_results.json')['passed'] for m in ['null','sensitivity'])
PLAN={'scope':'Local research candidate only; no API or score submission.',
      'architecture':'Frozen official-best neural OT forecast and decoded output; constrained residual gene-axis correction preserving each decoded PCA20 coordinate to1e-5. Gene axis is unchanged from round34 empirical-Bayes plus complementary-half reliability fit.',
      'objective':'0.5*(axis@x-axis_target)^2+0.05*||x-x_best||^2; subject to V@x=V@x_best, same positive support, expm1 row sum10000 and smooth bounded log-count gains.',
      'target':'axis_target=E9.5 source@axis+0.5*historical reliable residual length.0.5 is the existing conservative forecast coefficient, not the physical day interval.',
      'optimizer':'SLSQP,80iterations,ftol1e-10; analytical derivatives. Fixed fallback to unchanged best on convergence/constraint/objective failure.',
      'fixed':['Best neural parameters and sampling/labels','Best realized20D per-cell coordinates, hence geometry in this representation','Source2000cells,1044 shared-type rows,956 nonshared outputs','All zero supports','Full fitted axes and historical coefficient; no new strength search'],
      'limits':['Protection only holds in the original PCA20, not the unknown official representation or all genes.','No E10.5 truth or independent biological replicates.','Previous local gains did not transfer to official scores.','Residual historical means can contain batch/composition effects or reverse in the future.','No official evaluation recommended automatically from these checks.']}
(OUT/'candidate_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
model=joblib.load(R/'architecture_round4/fitted_neural_flow.joblib');V=model['pca_components'];axes=joblib.load(R/'shared_gene_axis_round34/candidate_axis_fits.joblib');par=np.load(R/'shared_gene_axis_round34/forecast_parameters.npz');src=par['source_indices'];selected=par['selected']
best=ad.read_h5ad(R/'decoder_round6/neural_ot_decode_E10.5.h5ad');raw=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad',backed='r');labels=raw.obs['celltype'].astype(str).to_numpy()[src];values=best.X.copy();unique,first,inverse=np.unique(src,return_index=True,return_inverse=True);source=raw.X[unique].toarray();optim=[];rows=[];corrected_targets=np.full(len(src),np.nan)
for c in model['types']:
    axis=axes[c];ix=np.flatnonzero(labels==c);type_stats=[]
    for j,r in enumerate(first):
        if labels[r]!=c:continue
        target=float(source[j]@axis['axis']+.5*axis['length']);pred,d=protected_decode(best.X[r],V,axis['axis'],target);values[inverse==j]=pred;corrected_targets[inverse==j]=target;rec={'type':c,'source_index':int(src[r]),**d};optim.append(rec);type_stats.append(rec)
    delta=values[ix].astype(float)-best.X[ix];dz=delta@V.T
    rows.append({'celltype':c,'n_output':len(ix),'axis_length':axis['length'],'max_PCA_change':float(np.max(abs(dz))),'mean_cell_gene_change':float(np.linalg.norm(delta,axis=1).mean()),'converged':sum(r['converged'] for r in type_stats),'accepted':sum(r['accepted'] for r in type_stats),'unique_cells':len(type_stats)})
    print(json.dumps(rows[-1]),flush=True)
assert np.array_equal(values[~selected],best.X[~selected]) and np.array_equal(values>0,best.X>0)
assert values.dtype==np.float32 and np.isfinite(values).all() and values.min()>=0
norms=np.expm1(values.astype(float)).sum(1);assert np.allclose(norms,10000,rtol=1e-6)
coords_before=best.X.astype(float)@V.T;coords_after=values.astype(float)@V.T;error=float(np.max(abs(coords_after-coords_before)));assert error<=1e-5
dest=OUT/f'{NAME}_E10.5.h5ad';result=ad.AnnData(X=values,obs=best.obs.copy(),var=best.var.copy());result.write_h5ad(dest,compression='gzip',compression_opts=1);check=ad.read_h5ad(dest);panel=read(ROOT/'panels/index.json')['T1:val']
assert np.array_equal(check.X,values) and check.var_names.tolist()==(ROOT/'panels'/panel['genes_file']).read_text().splitlines() and panel['min_cells']<=check.n_obs<=panel['max_cells'] and len(check.obs.columns)==0
np.savez_compressed(OUT/'forecast_parameters.npz',source_indices=src,selected=selected,best_realized_pca=coords_before,protected_realized_pca=coords_after,axis_targets=corrected_targets)
joblib.dump(axes,OUT/'candidate_axis_fits.joblib',compress=3)
diag={'shape':list(values.shape),'changed_rows':int(np.any(values!=best.X,axis=1).sum()),'frozen_nonshared_rows':int((~selected).sum()),'unique_optimized':len(optim),'converged':sum(d['converged'] for d in optim),'accepted':sum(d['accepted'] for d in optim),'max_realized_PCA_change':error,'max_gene_change':float(np.max(abs(values-best.X))),'row_sum_range':[float(norms.min()),float(norms.max())]}
inputs=[R/'decoder_round6/neural_ot_decode_E10.5.h5ad',R/'architecture_round4/fitted_neural_flow.joblib',R/'shared_gene_axis_round34/candidate_axis_fits.joblib',R/'shared_gene_axis_round34/forecast_parameters.npz',ROOT/'data/raw/T1/E9.5_RNA.h5ad',ROOT/'analysis/scripts/protected_residual_decoder.py']
manifest={**PLAN,'models':{NAME:{'architecture':PLAN['architecture']}},'files':{NAME:{'path':str(dest),'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}},'diagnostics':diag,'by_type':rows,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'official_evaluation':'not_submitted; no API calls'}
(OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'optimization_audit.json').write_text(json.dumps(optim,indent=2)+'\n');print(json.dumps(diag),flush=True)
