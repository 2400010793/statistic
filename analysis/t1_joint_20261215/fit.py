"""Freeze crossed selections and expression before accessing any target information."""
import argparse
from importlib.metadata import version
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from joint_common import (HERE,CLOCK,EARLY,KEYS,SOURCES,K,NTRAIN,POOLS,load_stage,digest,save,read,
    daysplit,project,score,select,group_means,forms,edit,csr_digest,hash_arrays,square_dist,guard_pairs)


def verify_early(cache,args):
    # No loading the evaluation manifest, target array, predicted score or target labels.
    names=('freeze.json','sensitivity_freeze.json','coarse_freeze.json','stress_freeze.json')
    f,s,c,t=[read(cache/n) for n in names]
    for info in (f,s,c,t):
        for name,h in info['code'].items():
            assert digest(CLOCK/name)==h,name
    for name,h in f['frozen'].items():assert digest(cache/name)==h
    assert t['selection_sha']==digest(cache/'private/stress/selected.npz')
    assert s['early_freeze']==c['early_freeze']==digest(cache/names[0])
    assert c['variants_sha']==digest(cache/names[1])
    for name,h in t['sources'].items():assert digest(cache/name)==h
    for p in (args.early/'E8.5_RNA.h5ad',args.early/'E9.5_RNA.h5ad',args.panel):
        assert digest(p)==f['inputs'][p.name]
    return f,s,c,t,{n:digest(cache/n) for n in names}


def main(args):
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    out,cache=args.out,args.clock
    out.mkdir(exist_ok=False,parents=True)
    priv=out/'private'
    priv.mkdir()
    f,s,c,t,prev=verify_early(cache,args)
    d=np.load(cache/'design.npz')
    raw=np.load(cache/'private/fit.npz')
    extra=np.load(cache/'private/stress/selected.npz')
    X8=load_stage(args.early/'E8.5_RNA.h5ad',args.panel)[0]
    X9=load_stage(args.early/'E9.5_RNA.h5ad',args.panel)[0]
    info=dict(inputs=f['inputs'],clock_freeze=prev,replicates=POOLS,
              scripts={name:digest(HERE/name) for name in ('protocol.md','fit.py','joint_common.py')},
              dependencies={'core.py':digest(EARLY/'core.py'),'research.py':digest(CLOCK/'research.py')},
              python=sys.version.split()[0],versions={pkg:version(pkg) for pkg in f['versions']},
              cases=[])
    for j,key in enumerate(KEYS):
        rec=c['cases'][j]
        assert rec['key']==key and rec['offset']==j*100
        cp=cache/'private'/'coarse'/(key+'.npz')
        assert digest(cp)==rec['sha']
        co=np.load(cp)
        s8=daysplit(X8.shape[0],8,j)
        s9=daysplit(X9.shape[0],9,j)
        hold=s9[NTRAIN:]
        tr9=s9[:NTRAIN]
        assert not np.intersect1d(tr9,hold).size and len(hold)==5057
        if j==0:
            assert np.array_equal(s8,d['idx8']) and np.array_equal(s9,d['idx9'])
            v,ctr,beta,high=raw['pca'],raw['center'],raw['coef'],d['later']
        else:
            path=cache/'private'/'variants'/(key+'.npz')
            assert digest(path)==next(row['file_sha'] for row in s['cases'] if row['key']==key)
            model=np.load(path)
            v,ctr,beta,high=model['v'],model['ctr'],model['beta'],model['high']
        centers=co['centers']
        z8=project(X8[s8[:NTRAIN]],v,ctr)
        z9=project(X9,v,ctr)
        g8=cdist(z8,centers,'sqeuclidean').argmin(1)
        g9=cdist(z9,centers,'sqeuclidean').argmin(1)
        g=g9[hold]
        assert np.array_equal(g,co['g9'])
        checks=[np.bincount(g8,minlength=K),np.bincount(g9[tr9],minlength=K)]
        assert np.array_equal(checks[0],rec['n8']) and np.array_equal(checks[1],rec['n9'])
        growth=np.log((checks[1]+.5)/(checks[0]+.5))
        pairs=d['pairs']
        assert np.array_equal(select(pairs,growth[g])[0],co['high'])
        assert np.array_equal(select(pairs,score(z9[hold],beta))[0],high)
        limited=extra['matched_'+key]
        near,far,swaps=guard_pairs(z9[hold],z9[tr9].mean(0),g,pairs,growth[g],limited)
        candidates=dict(copy=d['random'],clock=high,trend=co['high'],limited=limited,near=near,far=far)
        assert tuple(candidates)==SOURCES
        for name,ix in candidates.items():
            assert ((ix==pairs[:,:,0])|(ix==pairs[:,:,1])).all()
            assert all(len(np.unique(val))==2000 for val in ix)
        # Group means use only the 12,000 training rows at each stage.
        a=group_means(X8[s8[:NTRAIN]],g8)
        b=group_means(X9[tr9],g9[tr9])
        pooled=(checks[1]@b-checks[0]@a)/NTRAIN
        x=X9[hold]
        norm_x={}
        for mode in forms(key):
            pred,delta=edit(x,g,a,b,pooled,mode)
            assert np.array_equal(pred.indices,x.indices) and np.array_equal(pred.indptr,x.indptr)
            totals=np.add.reduceat(np.expm1(pred.data.astype('f8')),pred.indptr[:-1])
            assert np.max(np.abs(totals-10000))<.1
            norm_x[mode]=dict(hash=csr_digest(pred),rms=np.sqrt(delta.mean()),
                              max_row_sum_error=np.max(np.abs(totals-10000)),nnz=pred.nnz)
            del pred
        bw_full=float(np.median(square_dist(X9[tr9[:1000]].toarray().astype('f8'))[np.triu_indices(1000,1)]))
        stored=priv/(key+'.npz')
        np.savez(stored,b=b,a=a,pooled=pooled,v=v,ctr=ctr,centers=centers,hold=hold,g=g,
                 pairs=pairs,**candidates)
        info['cases'].append(dict(key=key,source_hash=hash_arrays(hold),private_hash=digest(stored),
                  train8_hash=hash_arrays(s8[:NTRAIN]),train9_hash=hash_arrays(tr9),band=rec['band'],
                  band_full=bw_full,edit=norm_x,swaps=swaps,
                  selection={name:dict(hash=hash_arrays(hold[ids]),
                    counts=[np.bincount(g[rows],minlength=K) for rows in ids]) for name,ids in candidates.items()}))
        print('Frozen',key,'sigma squared',round(bw_full,4),'changes',
              {name:round(np.mean([m[name]['reselected'] for m in swaps])) for name in ('near','far')},flush=True)
    save(out/'freeze.json',info)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('out','panel','early','clock'):parser.add_argument('--'+name,type=Path,required=True)
    with threadpool_limits(limits=2):main(parser.parse_args())
