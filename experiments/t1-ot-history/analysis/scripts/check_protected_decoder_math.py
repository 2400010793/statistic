"""Finite-difference checks and a real-cell equality/identity check."""
from pathlib import Path
import json,hashlib
import numpy as np
import joblib,anndata as ad
from scipy.optimize import check_grad
from protected_residual_decoder import evaluate,protected_decode

ROOT=Path(__file__).resolve().parents[2];R=ROOT/'analysis/results';OUT=R/'protected_neural_round35'
r=np.random.default_rng(35);old=r.uniform(.2,2,50);old=np.log1p(np.expm1(old)/np.expm1(old).sum()*10000);W=np.linalg.qr(r.normal(size=(50,5)))[0].T;theta=r.normal(size=5)*.1;target=float(W[-1]@old+.3)
e=check_grad(lambda x:evaluate(x,W,old,target)[0],lambda x:evaluate(x,W,old,target)[1],theta)
eps=1e-5;fd=np.column_stack([(evaluate(theta+np.eye(5)[i]*eps,W,old,target)[3]-evaluate(theta-np.eye(5)[i]*eps,W,old,target)[3])/(2*eps) for i in range(5)]);j=float(np.max(abs(fd-evaluate(theta,W,old,target)[4])));assert e<1e-5 and j<1e-6
V=joblib.load(R/'architecture_round4/fitted_neural_flow.joblib')['pca_components'];fit=joblib.load(R/'shared_gene_axis_round34/candidate_axis_fits.joblib')['AVC-CM'];best=ad.read_h5ad(R/'decoder_round6/neural_ot_decode_E10.5.h5ad',backed='r');axis=fit['axis'];x=np.asarray(best.X[0]);out,diag=protected_decode(x,V,axis,float(x@axis+.5*fit['length']));identity,_=protected_decode(x,V,axis,float(x.astype(float)@axis));assert np.array_equal(identity,x)
assert diag['accepted'] and np.max(abs(V@(out.astype(float)-x)))<1e-5
report={'gradient_error':float(e),'coordinate_jacobian_error':j,'identity_passed':True,'real_cell':diag,'scope':'Derivative/constraint check using one saved expression row and one fixed axis; not a biological label-matched prediction test.','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'math_checks.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
