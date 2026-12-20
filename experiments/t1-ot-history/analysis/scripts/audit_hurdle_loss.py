"""Verify analytic ridge optima; these are training losses, not forecast errors."""
from pathlib import Path
import json
import numpy as np
from scipy.special import logit

ROOT=Path(__file__).resolve().parents[2]/'analysis/results'
a=np.load(ROOT/'data_patterns/gene_patterns.npz')
fit=np.load(ROOT/'hurdle_round3/fit_parameters.npz')
eda=json.loads((ROOT/'data_patterns/training_patterns.json').read_text())
rows=[]
for k,c in enumerate(fit['types']):
    t=next(x for x in eda['shared_types'] if x['celltype']==c)
    n0,n1=t['n_early'],t['n_late']
    p0,p1=a['detection_early'][k],a['detection_late'][k]
    count=np.minimum(p0*n0,p1*n1)
    eligible=(p0>=.01)&(p1>=.01)&(count>=5)
    positive0=a['mean_early'][k,eligible]/p0[eligible]
    positive1=a['mean_late'][k,eligible]/p1[eligible]
    branches=[
        ('detection',logit((p1[eligible]*n1+.5)/(n1+1))-logit((p0[eligible]*n0+.5)/(n0+1)),
         np.full(eligible.sum(),fit['lambda_type'][k]),fit['detection_logit_drift'][k,eligible]),
        ('positive',np.log(positive1/positive0),fit['lambda_type'][k]*count[eligible]/(count[eligible]+20),
         fit['positive_log_mean_drift'][k,eligible])]
    for branch,delta,lam,v in branches:
        alpha=1/lam-1
        residual=float(np.sum((v-delta)**2))
        penalty=float(np.sum(alpha*v*v))
        zero=float(delta@delta)
        assert np.allclose(v,lam*delta) and residual+penalty<=zero+1e-8
        rows.append(dict(celltype=str(c),branch=branch,n_genes=int(eligible.sum()),zero_drift_loss=zero,
                         fitted_residual_loss=residual,penalty=penalty,total_objective=residual+penalty))
report={'scope':'Closed-form ridge objective on observed training moment differences. Not future prediction error.','rows':rows}
(ROOT/'hurdle_round3/fit_loss_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('Verified 22 fitted ridge objectives and their analytic optima.')
