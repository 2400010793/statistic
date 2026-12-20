"""Isolated new population-direction correction on same-stage reference splits."""
from pathlib import Path
import json
import numpy as np
import scipy.sparse as sp
from scipy.linalg import null_space
import anndata as ad
import joblib
from residual_axis_core import estimate_axis
from protected_residual_decoder import protected_decode
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'analysis/results';OUT=R/'population_direction_round40'
PLAN={'scope':'Three E9.5 same-stage splits with excluded common probes. Isolated added correction, not a whole-neural-model null or independent embryos.',
      'fixed':'Use fold0 training-only Q50; randomly split its E9.5 training set into two halves. 256 probes from excluded E9.5 checking set. Each replica fits its own EB axis; apply same half-missing rule with horizon1, a stricter duration than future0.5.',
      'gate':'Each added mean cell motion <=0.25 times norm of raw reference-half mean difference; zero axis is identity. Preserve normalization, positive support and49 orthogonal coordinates.'}
(OUT/'null_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
a=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad');X=sp.csr_matrix(a.X);del a
split=np.load(R/'validation_round11/split_indices.npz');train=split['outer0_stage1_train'];check=split['outer0_stage1_check']
Q=joblib.load(R/'expanded_protection_round36/fold0_protection.joblib')['basis']
rng=np.random.default_rng(2026112101);probes=np.sort(rng.choice(check,256,replace=False));base=X[probes].toarray();rows=[]
for rep in range(3):
    ia,ib=np.array_split(np.random.default_rng(2026112102+rep).permutation(train),2)
    assert not len(np.intersect1d(ia,ib)) and not len(np.intersect1d(probes,np.concatenate([ia,ib])))
    fit=estimate_axis(X[ia],X[ib],np.empty((0,Q.shape[1])));coeff=Q@fit['shrunken_history'];length=float(np.linalg.norm(coeff))
    if length<1e-10:pred=base.copy();err=0.;accepted=0
    else:
        axis=(coeff/length)@Q;guard=null_space((coeff/length)[None,:]).T@Q
        targets=base.astype(float)@axis+.5*length
        result=[protected_decode(b,guard,axis,t) for b,t in zip(base,targets)]
        pred=np.stack([p for p,_ in result]);accepted=sum(d['accepted'] for _,d in result)
        err=float(np.max(abs((pred.astype(float)-base)@guard.T)))
    motion=float(np.linalg.norm(pred.astype(float)-base,axis=1).mean());raw=float(np.linalg.norm(fit['history']))
    assert err<1e-5 and np.array_equal(pred>0,base>0) and np.allclose(np.expm1(pred.astype(float)).sum(1),10000,rtol=1e-6)
    rows.append({'rep':rep,'axis_length':length,'raw_half_mean_difference_norm':raw,'mean_added_motion':motion,'relative_motion':motion/max(raw,1e-12),'accepted':accepted,'protected_error':err})
    print(json.dumps(rows[-1]),flush=True)
report={'plan':PLAN,'rows':rows,'passed':all(r['relative_motion']<=.25 for r in rows),'probe_indices':probes.tolist()}
(OUT/'null_results.json').write_text(json.dumps(report,indent=2)+'\n')
