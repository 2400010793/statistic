import json,csv,time,sys
import numpy as np
from threadpoolctl import threadpool_limits
from fit_ext import P,f,load,sha
from sampling import zones,indices
import score_ext as s
def run(mode,lo,hi):
    assert mode in ['random','equal']
    path=P/('check_'+mode)
    path.mkdir(exist_ok=True)
    old=np.load(P/'frozen/fit.npz')
    src=load('E16.5'); target=load('E18.5')
    file=P/'C57BL6_metadata.csv.gz'
    zs=zones('E16.5',file);zt=zones('E18.5',file)
    coeff=json.loads((P/'beta.json').read_text())
    for d in range(lo,hi):
        t0=time.monotonic();bal=mode=='equal';seed=2026123200+d
        ids,=indices(zs,seed,1,bal);i,j=indices(zt,seed+100,2,bal)
        assert len(set(i)|set(j))==600 and len(set(ids))==300
        ref=src[ids].toarray(); group=old['group'][ids]
        mu=np.asarray(target[np.r_[i,j]].sum(axis=0,dtype='f8')).ravel()/600
        arms=[]
        for k,v in coeff.items():
            if k.startswith('seed') or k in ('cap100','uncapped'): continue
            z=ref if k=='copy' else f.correct_cells(ref,group,old['c'],old['b'],np.array(v))
            assert np.isfinite(z).all() and np.array_equal(z>0,ref>0)
            arms.append((k,'base',s.digest(ids),z))
        res=s.rowscore(d,arms,target[i].toarray(),target[j].toarray(),ref,mu,s.digest(i),s.digest(j))
        hist={r['predictor']:r for r in csv.DictReader((P/('archive_'+mode)/f'{d+1:02}.csv').open(encoding='utf-8-sig'))if r['policy']=='base'}
        for r in res:
            assert r['invalid_anchors']==''
            if r['predictor']in ['copy','once']:
                v=hist['damped' if r['predictor']=='once' else 'copy']
                for key in ['sources','score_half','ceiling_half','zero_hash']:assert r[key]==v[key]
                for key in s.KEYS+[p+'_skill'for p in s.KEYS]+['total','rmse_full']:assert abs(r[key]-float(v[key]))<1e-8
        s.save(path/f'{d+1:02}.csv',res)
        print(mode,d+1,round(time.monotonic()-t0,1),[round(e['total'],3)for e in res],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
