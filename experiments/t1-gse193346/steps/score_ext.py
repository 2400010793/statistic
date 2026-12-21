"""Same prediction templates and comparisons within each split. Computes the four VEC metrics locally, using external stage-specific anchors."""
import sys,hashlib,json,csv,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy import sparse,stats
import sklearn.decomposition as dec
from threadpoolctl import threadpool_limits
from fit_ext import sha,load,P,f
import core_metrics as kit
WEIGHTS=np.asarray([.25,.25,.30,.20])
KEYS=['des','dcs','mmd','css']
def de_block(y,r):
 test=stats.mannwhitneyu
 def tile(a,b,axis,alternative):
  assert axis==0 and alternative=='two-sided'
  v=[test(a[:,i:i+512],b[:,i:i+512],axis=axis,alternative=alternative) for i in range(0,a.shape[1],512)]
  return tuple(np.concatenate(b) for b in zip(*v))
 with patch.object(stats,'mannwhitneyu',tile):return kit.de_genes(y,r)
def metric(z,y,ref,de,pc):
 def get_de(a,b,alpha,min_lfc):
  assert a is y and b is ref and alpha==.05 and min_lfc==.25
  return de
 class FixedPCA:
  def __init__(self,n_components,random_state):
   assert n_components==pc.n_components==30 and random_state==pc.random_state==0
  def fit(self,a):
   assert a is y
   return pc
 with patch.object(kit,'de_genes',get_de):ds=kit.de_score(z,y,ref)
 with patch.object(dec,'PCA',FixedPCA):mm=kit.mmd_unbiased(z,y,seed=0)
 return [ds['score'],kit.de_direction(z,y,ref),mm,kit.variogram_score(z,y,seed=0)],ds
def post(arm,src,z,seed):
 assert np.array_equal(src.indices,z.indices) and np.array_equal(src.indptr,z.indptr)
 if arm=='base':return z
 rng=np.random.default_rng(seed)
 a=np.expm1(z.data.astype('f8'));col=z.indices;n=np.diff(z.indptr)
 if arm=='pois':
  d=1e4/np.minimum.reduceat(np.expm1(src.data.astype('f8')),src.indptr[:-1])
  a=rng.poisson(a*np.repeat(d/np.add.reduceat(a,z.indptr[:-1]),n)).astype('f8')
 elif arm=='u20':
  a*=rng.random(len(a))>=.20
 else:raise ValueError(arm)
 sm=np.add.reduceat(a,z.indptr[:-1]);assert sm.min()>0
 v=z.copy();v.data=np.log1p(a*np.repeat(1e4/sm,n)).astype('f4');v.eliminate_zeros()
 assert np.allclose(np.add.reduceat(np.expm1(v.data.astype('f8')),v.indptr[:-1]),1e4,rtol=1e-5)
 return v
def digest(z):return hashlib.sha256(z.tobytes()).hexdigest()[:20]
def save(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='') as stream:
  wr=csv.DictWriter(stream,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
def skill(raw,b,h):
 valid=[np.isfinite(b[i]) and np.isfinite(h[i])and (h[i]-b[i])*(1 if i<2 else -1)>1e-12 for i in range(4)]
 converted=[100*kit.skill(val,b[i],h[i],lower_is_better=i>=2)if valid[i]and np.isfinite(val) else np.nan for i,val in enumerate(raw)]
 return converted,float(np.dot(WEIGHTS,converted)),','.join(k for k,a in zip(KEYS,valid)if not a)
def rowscore(d,arms,y,cap,ref,all_mu,hash_y,hash_h):
 assert np.array_equal(arms[0][3],ref)
 de=de_block(y,ref);pc=dec.PCA(n_components=30,random_state=0).fit(y)
 fl,_=metric(ref,y,ref,de,pc);hi,_=metric(cap,y,ref,de,pc)
 r=[]
 for name,policy,ids,z in arms+[('ceiling','base','target',cap)]:
  raw,detail=metric(z,y,ref,de,pc)
  converted,total,invalid=skill(raw,fl,hi)
  nz=(z>0).sum(1)
  if name=='copy'and policy=='base' and not invalid:assert total==50.
  if name=='ceiling' and not invalid:assert total==100.
  item=dict(draw=d+1,predictor=name,policy=policy,sources=ids,score_half=hash_y,ceiling_half=hash_h,
       zero_hash=digest(np.packbits(z>0)),invalid_anchors=invalid,up=len(de[0]),dn=len(de[1]),
       **dict(zip(KEYS,raw)),**dict(zip([k+'_skill'for k in KEYS],converted)),total=total,mean_detected=nz.mean(),sd_detected=nz.std(),
       rmse_full=np.sqrt(np.mean((z.mean(axis=0,dtype='f8')-all_mu)**2)),mean_detected_in_test=np.count_nonzero(y,axis=1).mean())
  r.append(item)
 return r
def run(lo,hi):
 start=time.monotonic()
 folder=P/'frozen';rec=json.loads((folder/'locked.json').read_text())
 assert all(sha(P/k)==v for k,v in rec['files'].items())
 a=np.load(folder/'fit.npz');src=load('E16.5');adjusted=sparse.load_npz(folder/'adjusted.npz')
 assert (adjusted.shape==src.shape) and np.array_equal(src.indices,adjusted.indices) and np.array_equal(src.indptr,adjusted.indptr)
 armsdir=P/'splits';armsdir.mkdir(exist_ok=True)
 y=load('E18.5');all_mu=np.asarray(y.sum(axis=0,dtype='f8')).ravel()/y.shape[0]
 for d in range(lo,hi):
  t,h=np.split(np.random.default_rng(2026122200+d+2000).permutation(y.shape[0]),2)
  assert len(t)==len(h)==727 and len(set(t)|set(h))==1454
  initial=[]
  for j,(key,adj_key) in enumerate([('copy','damped'),('trend','trend_damped')]):
   rows=a['rows'][d,j];x=src[rows];mod=adjusted[rows]
   assert np.array_equal(f.correct_cells(x.toarray(),a['group'][rows],a['c'],a['b'],a['steps']),mod.toarray())
   for policy in ['base','u20','pois']:
    seed=2026122200+d+(3000 if policy=='u20' else 4000)
    before=post(policy,x,x,seed);after=post(policy,x,mod,seed)
    if policy!='pois':
     assert np.array_equal(before.indices,after.indices) and np.array_equal(before.indptr,after.indptr)
    initial.extend([(key,policy,digest(rows),before.toarray()),(adj_key,policy,digest(rows),after.toarray())])
  scores=rowscore(d,initial,y[t].toarray(),y[h].toarray(),initial[0][3],all_mu,digest(t),digest(h))
  save(armsdir/f'{d+1:02}.csv',scores)
  print(d+1,round(time.monotonic()-start,1),scores[0]['invalid_anchors'],scores[0]['up'],scores[0]['dn'],[round(z['total'],2)for z in scores],flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):run(int(sys.argv[1]),int(sys.argv[2]))
