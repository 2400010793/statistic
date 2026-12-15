"""Early-only allocation with the exact row-permutation expectation of the variance."""
import argparse
from itertools import permutations
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from allocation_fit import grouped, minimize_risk
from joint_common import (K, HERE, KEYS, NTRAIN, POOLS, load_stage, digest, read, save, hash_arrays,
                          daysplit, project)


def coefficient(total,squared,n,p):
    return squared.sum()/(p*n)-(total.sum()**2-total@total)/(n*(n-1)*p**2)


def fixture():
    toy=np.array([[1.,0.,0.],[1.1,2.,1.],[.5,.2,1.]])
    exact=coefficient(toy.sum(1),(toy**2).sum(1),*toy.shape)
    avg=np.mean([np.var(m,axis=0,ddof=1).mean() for m in product(*[permutations(v) for v in toy])])
    np.testing.assert_allclose(exact,avg,rtol=1e-13)
    return dict(permutations=216,calculated=exact,enumerated=avg)


def solve(m,score,w,coef,i,b,other):
    g=m['g']
    left,right=m['pairs'][i].T
    code,keys,cap,flow,good=grouped(left,right,g,score)
    base=np.bincount(g[left],minlength=K)
    goal=score@(b['limited_counts']-base)
    np.testing.assert_allclose(goal,b['score_target'])
    chosen,s=minimize_risk(base,cap,flow,score,b['budget'],goal,w*coef)
    noise=np.random.default_rng(POOLS[i]+30000).random(len(left))
    ids=left.copy()
    for key,qty in zip(keys,chosen):
        ix=np.flatnonzero(code==key)
        move=ix[np.argsort(noise[ix],kind='stable')[:qty]]
        ids[move]=right[move]
    cnt=np.bincount(g[ids],minlength=K)
    np.testing.assert_array_equal(cnt,s['counts'])
    assert np.count_nonzero(left!=ids)==b['budget'] and good[ids!=left].all()
    assert len(np.unique(ids))==2000 and min(cnt)>=1 and np.all((ids==left)|(ids==right))
    assert np.sum(w*coef/cnt)<=np.sum(w*coef/b['limited_counts'])*(1+2e-6)
    s.update(seed=POOLS[i],budget=b['budget'],changed_from_risk=np.count_nonzero(ids!=other),
          quota_tv_from_risk=np.sum(abs(cnt-b['risk']['counts']))/4000,
          selected_hash=hash_arrays(m['hold'][ids]))
    return ids,s


def main(args):
    if not __debug__:raise RuntimeError('Assertions required')
    file=args.out/'profile_freeze.json'
    if file.exists():raise FileExistsError(file)
    f=read(args.out/'freeze.json')
    a=read(args.out/'allocation_freeze.json')
    assert a['freeze']==digest(args.out/'freeze.json')
    for k,v in {**f['scripts'],**a['code']}.items():assert digest(HERE/k)==v
    for p in [args.source,args.panel]:assert digest(p)==f['inputs'][p.name]
    x=load_stage(args.source,args.panel)[0]
    checks=dict(allocation=digest(args.out/'allocation_freeze.json'),code={
        k:digest(HERE/k) for k in ['profile_plan.md','profile_fit.py','allocation_fit.py']},
        direct=fixture(),cases=[])
    for j,key in enumerate(KEYS):
        case=a['cases'][j]
        path=args.out/'private'/(key+'.npz')
        prev=args.out/'private'/('allocation_'+key+'.npz')
        assert case['private_hash']==digest(prev) and f['cases'][j]['private_hash']==digest(path)
        m=dict(np.load(path))
        risk=np.load(prev)['risk']
        idx=daysplit(x.shape[0],9,j)[:NTRAIN]
        assert hash_arrays(idx)==f['cases'][j]['train9_hash']
        train=x[idx]
        gt=cdist(project(train,m['v'],m['ctr']),m['centers'],'sqeuclidean').argmin(1)
        count=np.bincount(gt,minlength=K)
        np.testing.assert_array_equal(count,case['n9'])
        t=np.add.reduceat(train.data.astype('f8'),train.indptr[:-1])
        ss=np.add.reduceat(np.square(train.data,dtype='f8'),train.indptr[:-1])
        var=np.array([coefficient(t[gt==k],ss[gt==k],count[k],train.shape[1]) for k in range(K)])
        assert np.all(var>0)
        score=np.asarray(case['trend'])
        choices=[]
        for i,b in enumerate(case['batches']):
            print(key,POOLS[i],flush=True)
            choices.append(solve(m,score,count/NTRAIN,var,i,b,risk[i]))
        dst=args.out/'private'/('profile_'+key+'.npz')
        np.savez(dst,ids=np.stack([item[0] for item in choices]))
        checks['cases'].append(dict(key=key,private_hash=digest(dst),coefficient=var,
                 correlation=np.corrcoef(var,case['variance'])[0,1],batches=[item[1] for item in choices]))
    save(file,checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('out','source','panel'):parser.add_argument('--'+name,required=True,type=Path)
    with threadpool_limits(limits=2):main(parser.parse_args())
