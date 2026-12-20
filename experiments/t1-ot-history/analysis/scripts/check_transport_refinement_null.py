"""Fixed round23 same-time partitions, with round27 support/quadrature alternatives."""
from pathlib import Path
import json, hashlib
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
from transport_refinement_core import bridge_head, weighted_branch
from crosslabel_core import forecast
from residual_axis_core import decode

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/transport_refinement_round27'
saved=joblib.load(ROOT/'analysis/results/identity_round23/coarsening_fits.joblib')
joint=joblib.load(ROOT/'analysis/results/joint_boundary_round25/null_family_fits.joblib')
a=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad');X=sp.csr_matrix(a.X)
V=joblib.load(ROOT/'analysis/results/architecture_round4/fitted_neural_flow.joblib')['pca_components'];Z=np.asarray(X@V.T)
families={'Endothelium':['BEC','Endocardium'],'Foregut':['Epithelium','Hepatocyte']};rows=[];fits={}
for rep in range(3):
    for parent,children in families.items():
        for c in children:
            s=saved[f'{rep}_{c}_broad_family'];source=X[s['probe']].toarray()
            w=weighted_branch(Z,Z,s['source_pool'],s['late_training'],s['late_anchors'])
            heads={'independent_bridge':bridge_head(s['expert']),'joint_bridge':bridge_head(joint[f'{rep}_{parent}']['heads'][c]),'weighted_branch':w,'weighted_bridge':bridge_head(w)}
            fits[f'{rep}_{c}']=heads
            for name,e in heads.items():
                goal,_=forecast(Z[s['probe']],e['anchors'],e['gram'],e['kernel_bandwidth_squared'],e['cap'],e['corrected_mean'],e['corrected_coef'])
                pred=source.copy();convsum=0
                for j in range(len(source)):
                    pred[j],conv,_,_=decode(source[j],goal[j],V);convsum+=conv
                change=pred.astype(float)-source
                rows.append({'repeat':rep,'celltype':c,'method':name,'mean_cell_gene_false_motion':float(np.linalg.norm(change,axis=1).mean()),'mean_gene_false_motion':float(np.linalg.norm(change.mean(0))),'n_source':len(source),'decoder_converged':int(convsum)})
            print(json.dumps(rows[-1]),flush=True)
summary={m:{c:float(np.mean([r['mean_cell_gene_false_motion'] for r in rows if r['method']==m and r['celltype']==c])) for c in sum(families.values(),[])} for m in heads}
joblib.dump(fits,OUT/'null_fits.joblib',compress=3)
report={'scope':'Previously examined same-time coarsened-label control, same partitions and probes. Diagnostic only, not future error.','rows':rows,'summary':summary,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'null_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary),flush=True)
