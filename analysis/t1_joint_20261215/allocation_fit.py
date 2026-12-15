"""Quota optimization with a fixed number of swaps and a fixed interval of early growth."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from joint_common import (HERE,KEYS,POOLS,NTRAIN,K,P,digest,read,save,load_stage,project,daysplit,
                          group_means,hash_arrays)

ALLOC=('risk','equal_var')


def grouped(left,right,g,trends):
    a,b=g[left],g[right]
    good=trends[b]>trends[a]
    code=a*K+b
    keys,cap=np.unique(code[good],return_counts=True)
    flow=np.eye(K,dtype=int)[:,keys%K]-np.eye(K,dtype=int)[:,keys//K]
    return code,keys,cap,flow,good


def minimize_risk(base,cap,flow,score,swaps,goal,coeff):
    """For integers n>=1, 1/n=max_r (2r+1-n)/(r*(r+1)), r in [1, max(n-1,1)]."""
    m=flow.shape[1]
    dim=m+2*K
    upper=base+np.maximum(flow,0)@cap
    lower=np.maximum(1,base+np.minimum(flow,0)@cap)
    assert np.all((lower>0)&(lower<=upper)) and goal>0
    # Scale the objective to the risk of the random sample for conditioning.
    weights=coeff/np.sum(coeff/base)
    assert np.all(weights>0)
    obj=np.r_[np.zeros(m+K),weights]
    bounds=Bounds(np.r_[np.zeros(m),lower,np.zeros(K)],np.r_[cap,upper,np.ones(K)])
    eq=np.zeros((K+2,dim))
    eq[:K,:m]=-flow
    eq[:K,m:m+K]=np.eye(K)
    eq[K,:m]=1
    eq[K+1,m:m+K]=score
    goal0=score@base
    core=LinearConstraint(eq,np.r_[base,swaps,goal0+goal],np.r_[base,swaps,goal0+1.01*goal])
    # n + r*(r+1)*t >= 2*r+1 for the epigraph variable t, with t=1/n at optimum.
    ranges=[np.arange(a,max(a+1,b)) for a,b in zip(lower,upper)]
    rr=np.concatenate(ranges)
    owner=np.repeat(np.arange(K),[len(v) for v in ranges])
    rows=np.arange(len(rr))
    A=coo_matrix((np.r_[np.ones(len(rr)),rr*(rr+1)],
           (np.r_[rows,rows],np.r_[m+owner,m+K+owner])),shape=(len(rr),dim)).tocsc()
    epigraph=LinearConstraint(A,2*rr+1,np.inf)
    # Declare integer counts too, so the solver can branch on quota totals directly.
    sol=milp(obj,integrality=np.r_[np.ones(m+K),np.zeros(K)],bounds=bounds,
        constraints=[core,epigraph],options={'mip_rel_gap':1e-6})
    if not sol.success:raise RuntimeError(str(sol.message))
    chosen=np.rint(sol.x[:m]).astype(int)
    assert np.max(abs(sol.x[:m]-chosen))<1e-5
    count=base+flow@chosen
    score_change=score@(count-base)
    assert np.all((0<=chosen)&(chosen<=cap)) and chosen.sum()==swaps
    assert np.all(count>=1) and count.sum()==base.sum()
    assert goal-1e-6<=score_change<=1.01*goal+1e-6
    norm=np.sum(weights/count)
    np.testing.assert_allclose(norm,sol.fun,atol=3e-6)
    assert sol.mip_gap<=1.1e-6
    return chosen,dict(counts=count,score_change=score_change,gap=float(sol.mip_gap),
                       normalized_objective=norm,optimal_lower_bound=float(sol.mip_dual_bound))


def plan(meta,trend,w,variance,idx):
    g=meta['g']
    left,right=meta['pairs'][idx].T
    ref=meta['limited'][idx]
    code,keys,cap,flow,good=grouped(left,right,g,trend)
    swaps=int(np.count_nonzero(left!=ref))
    baseline=np.bincount(g[left],minlength=K)
    limited=np.bincount(g[ref],minlength=K)
    assert baseline.min()>0 and limited.min()>0
    score_target=trend@(limited-baseline)
    # Same independent stream used for the upstream matched-count random choice.
    noise=np.random.default_rng(POOLS[idx]+30000).random(len(left))
    avail=np.flatnonzero(good)
    ctrl=avail[np.argsort(noise[avail])[:swaps]]
    assert np.array_equal(np.sort(ctrl),np.flatnonzero(ref!=left))
    entries={}
    selections={}
    for name,cost in [('risk',w*variance),('equal_var',w)]:
        picks,entry=minimize_risk(baseline,cap,flow,trend,swaps,score_target,cost)
        ids=left.copy()
        for key,qty in zip(keys,picks):
            ix=np.flatnonzero(code==key)
            sel=ix[np.argsort(noise[ix],kind='stable')[:qty]]
            ids[sel]=right[sel]
        counts=np.bincount(g[ids],minlength=K)
        assert np.array_equal(counts,entry['counts'])
        assert np.count_nonzero(ids!=left)==swaps
        assert len(np.unique(ids))==2000 and np.all((ids==left)|(ids==right))
        assert np.all(trend[g[ids]]>=trend[g[left]])
        assert np.sum(cost/counts)<=np.sum(cost/limited)*(1+2e-6)
        entry.update(swaps=swaps,changed_from_limited=int(np.count_nonzero(ids!=ref)),
                     pre_risk=np.sum(w*variance/counts),equal_risk=np.sum(w/counts),
                     selected_hash=hash_arrays(meta['hold'][ids]))
        entries[name]=entry
        selections[name]=ids
    return selections,dict(seed=POOLS[idx],budget=swaps,score_target=score_target,
        limited_counts=limited,limited_pre_risk=np.sum(w*variance/limited),limited_equal_risk=np.sum(w/limited),
        **entries)


def brute_check():
    from itertools import product
    ix=np.array([1,2,2,4,5])
    orig=np.array([0,0,1,2,3])
    flow=np.eye(K,dtype=int)[:,ix]-np.eye(K,dtype=int)[:,orig]
    score=np.linspace(.5,3,K)**1.35
    cap=np.array([2,1,2,2,2])
    counts=np.array([3,4,5,3,2,6]+[2]*(K-6))
    feasible=np.array([vec for vec in product(*(range(c+1) for c in cap))
                       if sum(vec)==4 and np.min(counts+flow@vec)>0])
    goal=score@(flow@feasible[2])
    designs=[counts+flow@v for v in feasible if goal-1e-8<=score@(flow@v)<=goal*1.01+1e-8]
    assert len(designs)>0
    for co in (np.ones(K),1./(np.arange(K)+1)):
        val=min(np.sum(co/v) for v in designs)
        chosen,res=minimize_risk(counts,cap,flow,score,4,goal,co)
        np.testing.assert_allclose(np.sum(co/(counts+flow@chosen)),val,rtol=1e-10)
    return dict(feasible=len(designs),objectives_checked=2)


def main(args):
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    base=read(args.out/'freeze.json')
    dest=args.out/'allocation_freeze.json'
    if dest.exists():raise FileExistsError(dest)
    for f,h in base['scripts'].items():assert digest(HERE/f)==h
    meta_out=dict(freeze=digest(args.out/'freeze.json'),
                  code={n:digest(HERE/n) for n in ('allocation_fit.py','allocation_plan.md')},
                  enumeration=brute_check(),cases=[])
    for f in (args.panel,args.early/'E8.5_RNA.h5ad',args.early/'E9.5_RNA.h5ad'):
        assert base['inputs'][f.name]==digest(f)
    x8=load_stage(args.early/'E8.5_RNA.h5ad',args.panel)[0]
    x9=load_stage(args.early/'E9.5_RNA.h5ad',args.panel)[0]
    for j,key in enumerate(KEYS):
        case=base['cases'][j]
        path=args.out/'private'/(key+'.npz')
        assert case['key']==key and digest(path)==case['private_hash']
        m=dict(np.load(path))
        n=[]
        for day,x in ((8,x8),(9,x9)):
            ids=daysplit(x.shape[0],day,j)[:NTRAIN]
            assert hash_arrays(ids)==case['train%d_hash'%day]
            X=x[ids]
            z=project(X,m['v'],m['ctr'])
            g=cdist(z,m['centers'],'sqeuclidean').argmin(1)
            n.append(np.bincount(g,minlength=K))
        trend=np.log((n[1]+.5)/(n[0]+.5))
        w=n[1]/NTRAIN
        np.testing.assert_allclose(group_means(X,g),m['b'],rtol=0,atol=1e-10)
        energy=np.add.reduceat(np.square(X.data,dtype='f8'),X.indptr[:-1])
        variance=(np.bincount(g,weights=energy,minlength=K)-n[1]*(m['b']**2).sum(1))/(P*(n[1]-1))
        assert min(n[1])>1 and np.all(variance>0)
        decisions=[]
        for i in range(len(POOLS)):
            print('Solving',key,i,flush=True)
            decisions.append(plan(m,trend,w,variance,i))
        selections={name:np.stack([r[0][name] for r in decisions]) for name in ALLOC}
        dst=args.out/'private'/('allocation_'+key+'.npz')
        np.savez(dst,**selections)
        meta_out['cases'].append(dict(key=key,n8=n[0],n9=n[1],variance=variance,trend=trend,
               private_hash=digest(dst),batches=[q[1] for q in decisions]))
        print('Frozen',key,'max relative gap',max(b[1][a]['gap'] for b in decisions for a in ALLOC),flush=True)
    save(dest,meta_out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('out','panel','early'):parser.add_argument('--'+name,type=Path,required=True)
    with threadpool_limits(limits=2):main(parser.parse_args())
