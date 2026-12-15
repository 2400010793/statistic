"""Explain the observed sign reversal. This is post hoc and cannot affect any prediction."""
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from evaluate import cli,check_freeze,inputs
from boundaries import grouped_mean
from joint_common import (HERE,KEYS,K,load_stage,read,digest,save,project)


def loss_by_group(pred,origin,selected,target,weight,k):
    n,means=grouped_mean(pred,origin,selected,k)
    assert n.min()>0
    center=means.mean(0)
    by_pool=np.mean((means-target)**2,axis=2)
    mse=by_pool.mean(0)
    fixed=np.mean((center-target)**2,axis=1)
    scatter=np.mean((means-center)**2,axis=(0,2))
    np.testing.assert_allclose(mse,fixed+scatter,rtol=1e-10)
    return dict(mean_count=n.mean(0),mse=mse,offset=fixed,dispersion=scatter,
                rmse=np.sqrt(by_pool@weight),weighted_mse=mse@weight)


def describe(args):
    if not __debug__:raise RuntimeError('Assertions required')
    f,h=check_freeze(args)
    b=read(args.out/'boundary_freeze.json')
    report=read(args.out/'boundary_summary.json')
    opt=read(args.out/'allocation_freeze.json')
    assert digest(args.out/'allocation_freeze.json')==b['provenance']['allocation']
    dest=args.out/'exceptions.json'
    if dest.exists():raise FileExistsError(dest)
    x,y=[load_stage(file,args.panel)[0] for file in (args.source,args.target)]
    cases=[]
    # Select all raw risk-vs-copy reversals, not the largest contribution alone.
    for r in report['cases']:
        value=r['raw']['risk__copy']['within']
        if value is None or value<=0:continue
        key,block,k=r['split'],r['block'],r['k']
        j=KEYS.index(key)
        m,pool,truth,idx=inputs(args,f['cases'][j],j,x,y)
        path=args.out/'private'/'boundaries'/f'{key}_{block}.npz'
        assert b['cases'][3*j+block]['private_hash']==digest(path)
        model=dict(np.load(path))
        def labels(data):
            z=project(data,model['v'],model['center'])
            return cdist(z,model['k'+str(k)],'sqeuclidean').argmin(1)
        g,gt=labels(pool),labels(truth)
        target_n,mu=grouped_mean(truth,gt,np.arange(len(gt))[None,:],k)
        wt=target_n[0]/len(gt)
        p=args.out/'private'/('allocation_'+key+'.npz')
        assert digest(p)==opt['cases'][j]['private_hash']
        selectors={'copy':m['copy'],'risk':np.load(p)['risk']}
        arms={name:loss_by_group(pool,g,ids,mu[0],wt,k) for name,ids in selectors.items()}
        effect=(arms['risk']['rmse']/arms['copy']['rmse']-1).mean()
        np.testing.assert_allclose(value,effect,atol=1e-10)
        delta={field:wt*(arms['risk'][field]-arms['copy'][field]) for field in ('mse','offset','dispersion')}
        np.testing.assert_allclose(delta['mse'].sum(),
               arms['risk']['weighted_mse']-arms['copy']['weighted_mse'],atol=1e-12)
        old_t=cdist(project(truth,m['v'],m['ctr']),m['centers'],'sqeuclidean').argmin(1)
        shares={}
        for name,ids in selectors.items():
            counts=np.bincount((g[ids]*K+m['g'][ids]).ravel(),minlength=K*k).reshape(k,K)
            shares[name]=counts/counts.sum(1,keepdims=True)
        counts=np.bincount(gt*K+old_t,minlength=k*K).reshape(k,K)
        shares['target']=counts/counts.sum(1,keepdims=True)
        shifts={arm:np.abs(shares[arm]-shares['target']).sum(1)/2 for arm in selectors}
        cases.append(dict(split=key,block=block,k=k,target_indices=idx,relative=effect,
              source_n=np.bincount(g,minlength=k),target_n=target_n[0],weights=wt,
              arms=arms,difference=delta,conditional_tv=shifts))
    save(dest,dict(code=digest(HERE/'exceptions.py'),target=h,
         boundary_summary=digest(args.out/'boundary_summary.json'),cases=cases))
    print('All raw risk-vs-copy reversals',len(cases),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):describe(cli(__doc__).parse_args())
