"""All-gene sample means, quota risk, missing support and independent PCA checks."""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from evaluate import cli,check_freeze,inputs,materialize
from joint_common import (HERE, K, P, CORE, SOURCES, POOLS, KEYS, forms,
    load_stage, project, group_means, mean_x, read, save, digest)


def batch_means(mat,g,idx):
    """A sparse membership matrix with one row for each (pool, group) pair."""
    n,m=idx.shape
    r=(K*np.arange(n)[:,None]+g[idx]).ravel()
    ix=idx.ravel()
    count=np.bincount(r,minlength=n*K)
    mask=csr_matrix((1./count[r],(r,ix)),shape=(n*K,len(g)))
    means=(mask@mat).toarray().reshape(n,K,P)
    return count.reshape(n,K),means


def analysis(args):
    manifest,h=check_freeze(args)
    head=dict(freeze=digest(args.out/'freeze.json'),target_sha=h,
              code={p:digest(HERE/p) for p in ('means.py','evaluate.py')})
    x=load_stage(args.source,args.panel)[0]
    y=load_stage(args.target,args.panel)[0]
    dest=args.out/'blocks'/'means'
    dest.mkdir(parents=True,exist_ok=True)
    for j,case in enumerate(manifest['cases']):
        key=case['key']
        path=dest/(key+'.json')
        if path.exists():
            assert read(path)['provenance']==head
            continue
        m,a,b,idhash=inputs(args,case,j,x,y)
        g=m['g']
        tot=np.bincount(g,minlength=K)
        assert tot.min()>1
        centers=m['centers']
        zt=project(b,m['v'],m['ctr'])
        gt=cdist(zt,centers,'sqeuclidean').argmin(axis=1)
        target=group_means(b,gt)
        tw=np.bincount(gt,minlength=K)/len(gt)
        overall=mean_x(b)
        np.testing.assert_allclose(tw@target,overall,atol=1e-10)
        current=mean_x(a)
        actual=overall-current
        cov=np.cov(zt.T,ddof=1)
        denom=np.linalg.norm(cov)
        counts={n:np.asarray(case['selection'][n]['counts']) for n in SOURCES}
        served=np.all(np.stack([counts[name]>0 for name in SOURCES]),axis=0)
        common=served*tw
        omitted=1-common.sum(1)
        common=common/common.sum(1,keepdims=True)
        result=dict(provenance=head,case=key,target_indices=idhash,
            target_group_n=np.bincount(gt,minlength=K),source_group_n=tot,
            common_excluded=np.maximum(omitted,0),common_mask=served.astype(int),forms={})
        for mode in forms(key):
            pred,en=materialize(a,m,case,mode)
            z=project(pred,m['v'],m['ctr'])
            new=cdist(z,centers,'sqeuclidean').argmin(axis=1)
            if mode=='raw':np.testing.assert_array_equal(new,g)
            mu=group_means(pred,g)
            sq=np.mean((mu-target)**2,axis=1)
            energy=np.add.reduceat(np.square(pred.data,dtype='f8'),pred.indptr[:-1])
            var=(np.bincount(g,weights=energy,minlength=K)-tot*(mu*mu).sum(1))/(P*(tot-1))
            assert np.all(var>0)
            data=dict(group_bias_mse=sq,group_mean_variance=var,arms={})
            for name in (SOURCES if mode in ('raw','step') else CORE):
                idx=m[name]
                n,means=batch_means(pred,g,idx)
                np.testing.assert_array_equal(n,counts[name])
                loss=np.mean((means-target)**2,axis=2)
                group_frac=n/idx.shape[1]
                absent=n==0
                missing=absent@tw
                within=[None if np.any(mask) else float(np.sqrt(tw@err)) for mask,err in zip(absent,loss)]
                uniform=[None if np.any(mask) else float(np.sqrt(err.mean())) for mask,err in zip(absent,loss)]
                sub_mse=np.sum(common*loss,axis=1)
                mixed=np.einsum('ik,ikj->ij',group_frac,means)
                # All-gene means are independent of any group score definition.
                np.testing.assert_allclose(mixed[0],mean_x(pred[idx[0]]),rtol=0,atol=1e-10)
                jump=mixed-current
                cosine=(jump@actual)/(np.linalg.norm(jump,axis=1)*np.linalg.norm(actual))
                c=np.array([np.linalg.norm(np.cov(z[rows].T,ddof=1)-cov)/denom for rows in idx])
                arm=dict(pooled=np.sqrt(np.mean((mixed-overall)**2,axis=1)),cosine=cosine,
                    cov_direct=c,tv=np.sum(abs(group_frac-tw),axis=1)/2,
                    min_rows=n.min(1),absent_n=absent.sum(1),missing=missing,
                    within=within,equal=uniform,common=np.sqrt(sub_mse),common_mse=sub_mse,
                    reclassified=(g[idx]!=new[idx]).mean(1),edit_rms=np.sqrt(en[idx].mean(1)))
                if name in CORE:
                    # Conditional on the quota, each within-group subset is equiprobable
                    # for a group-only rule with uniform candidate permutation.
                    variance=(1/np.maximum(n,1)-1/tot)*var
                    bias=common@sq
                    sampling=np.sum(common*variance,axis=1)
                    arm.update(expected_mse=bias+sampling,bias_mse=bias,sampling_mse=sampling)
                data['arms'][name]=arm
                del means
            result['forms'][mode]=data
            del pred,z
        print(key,'trend missing pools',sum(v>0 for v in result['forms']['raw']['arms']['trend']['missing']),
              'avg common RMSE',[(n,round(np.mean(a['common']),6)) for n,a in result['forms']['raw']['arms'].items()],flush=True)
        temp=path.with_suffix('.tmp')
        save(temp,result)
        temp.replace(path)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        analysis(cli(__doc__).parse_args())
