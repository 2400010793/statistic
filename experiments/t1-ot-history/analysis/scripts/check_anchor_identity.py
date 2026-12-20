"""Zero-displacement mechanism control with frozen anchors, not forecast scoring."""
from pathlib import Path
import ast,json,hashlib
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
import anndata as ad
import joblib
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/anchor_round12';FLOW=ROOT/'analysis/results/architecture_round4'
ns={'np':np,'minimize':minimize,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
for filename,func in [('fit_decoder_t1.py','evaluate'),('fit_gaussian_transport_t1.py','optimize')]:
 tree=ast.parse((ROOT/'analysis/scripts'/filename).read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==func)
 exec(compile(ast.Module(body=[node],type_ignores=[]),filename,'exec'),ns)
m=joblib.load(FLOW/'fitted_neural_flow.joblib');V=m['pca_components'];ns['V']=V
p=np.load(FLOW/'generation_parameters.npz');src=p['uniform_source_indices']
a=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad');source=sp.csr_matrix(a.X)[src].toarray();labels=a.obs['celltype'].astype(str).to_numpy()[src];del a
legacy=np.asarray(ad.read_h5ad(FLOW/'neural_ot_E10.5.h5ad').X);targets=source@V.T
unique,first,inverse=np.unique(src,return_index=True,return_inverse=True);mask=np.isin(labels,m['types']);result={}
for name,anchor in [('legacy_neural_anchor',legacy),('raw_E9_source',source)]:
 values=anchor.copy()
 for j,r in enumerate(first):
  if mask[r]:values[inverse==j]=ns['optimize'](anchor[r],targets[r])[0]
 result[name]={'max_absolute_difference_from_source':float(np.max(np.abs(values-source))),
  'mean_L2_difference_from_source_shared':float(np.linalg.norm(values[mask]-source[mask],axis=1).mean()),
  'zero_support_disagreements_from_source':int(np.sum((values>0)!=(source>0))),
  'mean_target_residual_shared':float(np.linalg.norm((values@V.T-targets)[mask],axis=1).mean()),
  'bitwise_identity_to_source':bool(np.array_equal(values,source))}
assert result['raw_E9_source']['bitwise_identity_to_source']
report={'scope':'Set future target equal to original source coordinates while keeping anchors frozen. This is a mechanism identity check, not a biological validation or a rerun of the old neural donor-selection process.',
 'results':result,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'zero_displacement_control.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(result,indent=2))
