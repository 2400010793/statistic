"""Paired scores keeping the previous E16.5 sources & E18.5 halves. One candidate at a time."""
import sys,time,json,csv,hashlib
from pathlib import Path
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from fit_ext import P,load,sha,f
import score_ext as s

def run(start,stop):
    assert all(sha(P/k)==v for k,v in json.loads((P/'audit_pre.json').read_text()).items())
    coeff=json.loads((P/'beta.json').read_text())
    old=np.load(P/'frozen/fit.npz')
    refsrc=load('E16.5')
    adj=sparse.load_npz(P/'frozen/adjusted.npz')
    yy=load('E18.5');mu=np.asarray(yy.sum(0,dtype='f8')).ravel()/len(yy.indptr[:-1])
    (P/'draws').mkdir(exist_ok=True)
    for d in range(start,stop):
        tm=time.monotonic()
        ids=old['rows'][d,0]
        assert len(np.unique(ids))==len(ids)==512
        ref=refsrc[ids].toarray()
        group=old['group'][ids]
        i,j=np.split(np.random.default_rng(2026124200+d).permutation(yy.shape[0]),2)
        assert len(i)==len(j)==727 and len(np.intersect1d(i,j))==0
        y,cap=yy[i].toarray(), yy[j].toarray()
        de=s.de_block(y,ref)
        pc=s.dec.PCA(n_components=30,random_state=0).fit(y)
        floor,_=s.metric(ref,y,ref,de,pc)
        high,_=s.metric(cap,y,ref,de,pc)
        assert s.skill(floor,floor,high)[1]==50 and s.skill(high,floor,high)[1]==100
        hist={r['predictor']:r for r in csv.DictReader((P/'archive'/f'{d+1:02}.csv').open(encoding='utf-8-sig'))if r['policy']=='base'}
        saved={};out=[]
        for k,v in coeff.items():
            if tuple(v) in saved:
                r=dict(saved[tuple(v)],method=k);out.append(r);continue
            z=ref if k=='copy' else f.correct_cells(ref,group,old['c'],old['b'],np.array(v))
            if k=='once':np.testing.assert_array_equal(z,adj[ids].toarray())
            assert np.isfinite(z).all() and np.array_equal(ref>0,z>0)
            assert np.allclose(np.expm1(z.astype('f8')).sum(1),10000,rtol=1e-5)
            raw= floor if k=='copy' else s.metric(z,y,ref,de,pc)[0]
            convert,total,invalid=s.skill(raw,floor,high);assert not invalid and np.isfinite(total)
            r=dict(draw=d+1,method=k,sources=s.digest(ids),score_half=s.digest(i),ceiling_half=s.digest(j),
                     zero_hash=s.digest(np.packbits(z>0)),prediction=s.digest(z),up=len(de[0]),dn=len(de[1]),
                     **dict(zip(s.KEYS,raw)),**dict(zip([p+'_skill'for p in s.KEYS],convert)),total=total,
                     rmse_full=np.sqrt(np.mean((z.mean(0,dtype='f8')-mu)**2)))
            if k in ('copy','once'):
                prev=hist['copy'if k=='copy'else 'damped']
                for key in ['sources','score_half','ceiling_half','zero_hash']: assert r[key]==prev[key]
                for key in s.KEYS+[p+'_skill'for p in s.KEYS]+['total','rmse_full']:
                    assert abs(float(prev[key])-r[key])<1e-8,(key,prev[key],r[key])
                if k=='once': print('matched copy and original',d+1,round(total,6),flush=True)
            saved[tuple(v)]=r;out.append(r)
            del z
        s.save(P/'draws'/f'{d+1:02}.csv',out)
        print(d+1,round(time.monotonic()-tm,2),len(saved),[round(r['total'],3)for r in out[:18]],flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):run(*map(int,sys.argv[1:3]))
