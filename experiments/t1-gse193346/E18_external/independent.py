"""Check the paired split and unmodified four score functions without caching or tiling. No estimated biological labels."""
import csv,json,numpy as np,sys
from pathlib import Path
from threadpoolctl import threadpool_limits
from scipy import sparse
from fit_ext import P,load,I,sha
import original_formal as f
import core_metrics as vec
def test(d):
 frozen=P/'frozen';fit=np.load(frozen/'fit.npz');rows=fit['rows'][d,0]
 X=load('E16.5')[rows].toarray()
 Z=f.correct_cells(X,fit['group'][rows],fit['c'],fit['b'],fit['steps'])
 Y=load('E18.5').toarray();i,j=np.split(np.random.default_rng(2026124200+d).permutation(len(Y)),2)
 real=Y[i]; upper=Y[j]
 def scores(x):
  return np.array([vec.de_score(x,real,X)['score'],vec.de_direction(x,real,X),vec.mmd_unbiased(x,real),vec.variogram_score(x,real)])
 b=scores(X);h=scores(upper)
 # Same stream for detected positions, different implementation on dense rows.
 mask=Z>0; gen=np.random.default_rng(2026125200+d);keep=gen.random(mask.sum())>=.2
 thinned=Z.copy();values=np.expm1(thinned.astype('f8'));values[mask]*=keep
 thinned=np.log1p(values*(1e4/values.sum(axis=1,keepdims=True))).astype('f4')
 old=list(csv.DictReader((P/'splits'/f'{d+1:02d}.csv').open(encoding='utf-8-sig')))
 results=[]
 for model,policy,raw in [('copy','base',b),('ceiling','base',h),('damped','base',scores(Z)),('damped','u20',scores(thinned))]:
  transformed=np.array([100*vec.skill(raw[t],b[t],h[t],lower_is_better=t>=2)for t in range(4)])
  total=transformed@np.array([.25,.25,.30,.20])
  r=next(r for r in old if r['predictor']==model and r['policy']==policy)
  err=np.abs(raw-np.array([float(r[k])for k in ('des','dcs','mmd','css')]))
  print('split',d+1,model,policy,'raw max error',err.max(),'total',total,'difference',abs(total-float(r['total'])),flush=True)
  assert err.max()<1e-6 and abs(float(r['total'])-total)<1e-3
  results.append(dict(model=model,policy=policy,total=total,max_raw_error=err.max(),total_difference=abs(float(r['total'])-total)))
 return results
if __name__=='__main__':
 with threadpool_limits(limits=1):
  out={str(d+1):test(d)for d in [0,11]}
 (P/'direct_checks.json').write_text(json.dumps(out,indent=2)+'\n')
