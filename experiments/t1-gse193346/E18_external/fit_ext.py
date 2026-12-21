"""Fit with allowed data only. No outcome array imported. Frozen source method adapted to smaller stage sizes."""
from pathlib import Path
from threadpoolctl import threadpool_limits
from scipy import sparse
import numpy as np, json, hashlib
import original_formal as f
import sklearn, scipy, sys
P=Path(__file__).resolve().parent
I=P/'input'/'C57BL6';N=512;K=12
STAGES=['E14.5','E15.5','E16.5']
def load(age):
 assert age in STAGES+['E18.5']
 z=sparse.load_npz(I/(age+'.npz')).tocsr(); rec=json.loads((I/'record.json').read_text())
 h=hashlib.sha256()
 for v in (z.indptr,z.indices,z.data):h.update(v.tobytes())
 assert h.hexdigest()==rec['verified_stages'][age]['count_array_sha256']
 assert z.shape[1]==30976 and z.data.min()>0
 v=z.data.astype('f8')
 z.data=np.log1p(v*np.repeat(1e4/np.add.reduceat(v,z.indptr[:-1]),np.diff(z.indptr))).astype('f4')
 return z
def quota(weight,caps):
 w=np.array(weight,'f8'); c=np.array(caps); assert np.sum(c)>=N
 ideal=N*w/w.sum();v=np.minimum(c,np.floor(ideal).astype(int))
 for j in range(N-v.sum()):
  k=np.argmax(np.where(v<c,ideal-v,-np.inf));v[k]+=1
 assert v.sum()==N and (v<=c).all()
 return v
def sha(p):return f.sha256(p)
def pick(group,counts,trend,seed):
 pools=[];alt=[];rng=np.random.default_rng(seed)
 for k in range(K):
  ordered=rng.permutation(np.flatnonzero(group==k))
  pools.append(ordered[:counts[k]]);alt.append(ordered[:trend[k]])
 order=rng.permutation(N)
 pool=np.concatenate(pools)[order];alt=np.concatenate(alt)[order]
 assert len(np.unique(pool))==len(np.unique(alt))==N
 return np.stack((pool,alt))
def main():
 assert sha(P/'protocol.md')==(P/'protocol.sha256').read_text().split()[0]
 x=[load(s)for s in STAGES];rng=np.random.default_rng(f.SEED)
 sample=np.vstack([f.normalize_log(z[rng.choice(z.shape[0],min(1500,z.shape[0]),replace=False)]) for z in x[:2]])
 pc=f.PCA(20,svd_solver='randomized',random_state=f.SEED).fit(sample)
 km=f.KMeans(K,n_init=10,random_state=f.SEED).fit(pc.transform(sample))
 g=[f.assign(a,pc,km)for a in x]
 counts=np.array([np.bincount(j,minlength=K)for j in g])
 print('groups',counts,flush=True)
 valid=(counts[0]>0)&(counts[1]>=2)&(counts[2]>0)
 def avg(a,ix):
  if len(ix)==0:return np.zeros(a.shape[1])
  return np.asarray(a[ix].sum(axis=0,dtype='f8')).ravel()/len(ix)
 def means(z,idx):
  return np.stack([avg(z,np.flatnonzero(idx==k))for k in range(K)])
 a,b,c=[means(z,idx)for z,idx in zip(x,g)]
 rng=np.random.default_rng(f.SEED)
 halves=np.stack([np.stack([avg(x[1],ii)for ii in np.array_split(rng.permutation(np.flatnonzero(g[1]==k)),2)]) for k in range(K)]).transpose(1,0,2)
 steps=f.step_sizes(a,halves,c)
 steps[~valid]=0
 if valid.all():
  assert all(np.array_equal(left,f.group_means(z,idx)) for left,z,idx in zip((a,b,c),x,g))
  reference=f.split_means(x[1],g[1])
  assert np.array_equal(halves,reference)
  formal_steps=f.step_sizes(a,reference,c)
  print('max layout difference',np.max(np.abs(steps-formal_steps)),flush=True)
  np.testing.assert_allclose(steps,formal_steps,rtol=1e-10,atol=1e-12)
  steps=formal_steps
 print('coefficients',steps,flush=True)
 r=counts/counts.sum(1)[:,None]
 current=quota(r[2],counts[2])
 # With no preceding analogue, use multiplier 1 rather than an infinite weight.
 factor=np.divide(r[2],r[1],out=np.ones_like(r[2]),where=r[1]>0)**.25
 trend=quota(r[2]*factor,counts[2])
 print('quotas',current,trend,flush=True)
 ids=np.stack([pick(g[2],current,trend,2026122200+j)for j in range(12)])
 source=x[2].toarray(); adj=f.correct_cells(source,g[2],c,b,steps)
 assert np.isfinite(adj).all()and np.allclose(np.expm1(adj.astype('f8')).sum(1),1e4,rtol=1e-5)
 out=P/'frozen';out.mkdir(exist_ok=True)
 np.savez(out/'fit.npz',rows=ids,steps=steps,group=g[2],b=b,c=c)
 sparse.save_npz(out/'adjusted.npz',sparse.csr_matrix(adj))
 facts=dict(stages=STAGES,n_source=N,seed=f.SEED,k=K,n_pc=20,counts=counts.tolist(),valid=valid.tolist(),steps=steps.tolist(),current=current.tolist(),trend=trend.tolist(),replaced=int(abs(current-trend).sum()//2),changed_rows=int(np.sum(np.any(source!=adj,axis=1))),genes=source.shape[1],python=sys.version.split()[0],numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__)
 facts['files']={file:sha(P/file) for file in ['frozen/fit.npz','frozen/adjusted.npz','protocol.md','fit_ext.py','original_formal.py','core_metrics.py','extract.py','input/C57BL6/record.json']}
 (out/'locked.json').write_text(json.dumps(facts,indent=2)+'\n')
 print('Fitted without loading the held-out expression matrix',facts['changed_rows'],flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
