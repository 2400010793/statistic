"""Arithmetic/identity check of our archived score receipts and diagnostic on fixed predictions."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
import anndata as ad
def sha(p):
 with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
inputs=Path(sys.argv[1]); receipts=Path(sys.argv[2]);out=Path(sys.argv[3])
keys=('de_score','de_direction','mmd_u','variogram')
w=np.array([.25,.25,.30,.20])
S=[];mats=[]
for name in ('copylast','damped_group'):
 r=json.loads((receipts/(name+'.json')).read_text())
 p=inputs/(name+'_E12.5.h5ad')
 assert r['sha256']==sha(p) and r['split']=='test' and r['filename']==p.name
 obj=ad.read_h5ad(p);x=obj.X
 if hasattr(x,'toarray'):x=x.toarray()
 assert x.shape==(2000,32285) and np.isfinite(x).all() and x.min()>=0
 mats.append((x,tuple(obj.var_names)))
 vals=np.array([r['metrics'][k] for k in keys])
 assert abs(vals@w-r['headline'])<1e-4
 S.append(dict(name=name,sha256=sha(p),date=r['scored_at'],values=vals.tolist(),total=r['headline']))
assert mats[0][1]==mats[1][1]
a,b=[p[0]for p in mats]
assert np.array_equal(a>0,b>0)
nz=(b>0).sum(1);dm=np.asarray(S[1]['values'])-np.asarray(S[0]['values'])
x=dict(names=keys,weights=w.tolist(),official=S,contribution=(w*dm).tolist(),difference=round(S[1]['total']-S[0]['total'],4),changed=int(np.any(a!=b,axis=1).sum()),support_differences=int(((a>0)!=(b>0)).sum()),average_detection=nz.mean(),sd_detection=nz.std(),mean_after20_expected=.8*nz.mean(),midpoint=.9*nz.mean(),source='Archived team receipts and SHA-256 matched frozen predictions. No hidden truth. Midpoint compares absolute errors of two mean predictions only.')
print(json.dumps(x,indent=2))
(out/'E12.5_回执与预测表核验.json').write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
