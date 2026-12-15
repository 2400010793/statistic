"""Independently refit early evaluation partitions on disjoint rows, keeping predictions fixed."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from evaluate import check_freeze, inputs, materialize
from joint_common import (HERE, KEYS, POOLS, NTRAIN, daysplit, digest, read, save,
                          hash_arrays, project, load_stage)
from summarize import csv_write
from diagnostic_stats import boundary_summary, B_ARMS, WIDTHS


def fit(args):
    f=read(args.out/'freeze.json')
    for path in (args.panel,args.early/'E8.5_RNA.h5ad',args.early/'E9.5_RNA.h5ad'):
        assert digest(path)==f['inputs'][path.name]
    x8,x9=[load_stage(args.early/('E%d.5_RNA.h5ad'%d),args.panel)[0] for d in (8,9)]
    dest=args.out/'boundary_freeze.json'
    if dest.exists():raise FileExistsError(dest)
    head=dict(allocation=digest(args.out/'allocation_freeze.json'),freeze=digest(args.out/'freeze.json'),
              code={n:digest(HERE/n) for n in ('boundaries.py','robustness_plan.md','diagnostic_stats.py')})
    out=args.out/'private'/'boundaries'
    out.mkdir(exist_ok=True,parents=True)
    cases=[]
    for j,key in enumerate(KEYS):
        i8=daysplit(x8.shape[0],8,j)[:NTRAIN]
        i9=daysplit(x9.shape[0],9,j)[:NTRAIN]
        assert hash_arrays(i8)==f['cases'][j]['train8_hash']
        assert hash_arrays(i9)==f['cases'][j]['train9_hash']
        for b in range(3):
            seed=26121540+10*j+b
            x=i8[1500*(b+1):1500*(b+2)] if b!=2 else i8[:0]
            y=i9[1500*(b+1):1500*(b+2)] if b!=2 else i9[4500:7500]
            assert not np.intersect1d(i8[:1500],x).size and not np.intersect1d(i9[:1500],y).size
            data=np.vstack([x8[x].toarray(),x9[y].toarray()]).astype('f8')
            assert len(data)==3000
            pca=PCA(20,svd_solver='randomized',random_state=seed).fit(data)
            v=np.ascontiguousarray(pca.components_.T)
            center=pca.mean_@v
            z=project(data,v,center)
            del data
            models={'k'+str(k):KMeans(k,n_init=10,random_state=seed).fit(z).cluster_centers_ for k in WIDTHS}
            path=out/f'{key}_{b}.npz'
            np.savez(path,v=v,center=center,**models)
            cases.append(dict(key=key,block=b,seed=seed,rows8=len(x),rows9=len(y),
                              train_hash=hash_arrays(x,y),private_hash=digest(path)))
            print(key,b,seed,'frozen',flush=True)
    save(dest,dict(provenance=head,cases=cases))


def grouped_mean(pred,g,ids,k):
    """ids gives a batch of row indices. Empty groups get zero weight downstream."""
    batches=ids.shape[0]
    r=(np.arange(batches)[:,None]*k+g[ids]).ravel()
    count=np.bincount(r,minlength=k*batches)
    W=csr_matrix((1./count[r],(r,ids.ravel())),shape=(batches*k,len(g)))
    return count.reshape(batches,k),(W@pred).toarray().reshape(batches,k,-1)


def compare(predictions,arms,g,gt,truth,k):
    ns=np.bincount(g,minlength=k)
    n,y=grouped_mean(truth,gt,np.arange(len(gt))[None,:],k)
    n,y=n[0],y[0]
    tw=n/n.sum()
    counts={arm:np.array([np.bincount(g[row],minlength=k) for row in ids]) for arm,ids in arms.items()}
    support=np.all([a>0 for a in counts.values()],axis=0)&(n>0)
    weights=support*tw
    lost=np.maximum(0,1-weights.sum(1))
    weights/=weights.sum(1,keepdims=True)
    equal=support/support.sum(1,keepdims=True)
    rows=[]
    for mode,pred in predictions.items():
        for arm,ids in arms.items():
            c,x=grouped_mean(pred,g,ids,k)
            np.testing.assert_array_equal(counts[arm],c)
            loss=np.mean(np.square(x-y),axis=2)
            shared=np.sqrt((weights*loss).sum(1))
            uniform=np.sqrt((equal*loss).sum(1))
            missing=(c==0)@tw
            tv=np.abs(c/ids.shape[1]-tw).sum(1)/2
            for i,seed in enumerate(POOLS):
                full=None if missing[i]>0 else np.sqrt(tw@loss[i])
                rows.append(dict(seed=seed,sample=arm,edit=mode,common=shared[i],equal=uniform[i],
                     excluded=lost[i],tv=tv[i],within=full,missing=missing[i]))
            del x
    return dict(source_n=ns,target_n=n,rows=rows)


def evaluate(args):
    f,h=check_freeze(args)
    b=read(args.out/'boundary_freeze.json')
    a=read(args.out/'allocation_freeze.json')
    assert b['provenance']['allocation']==digest(args.out/'allocation_freeze.json')
    assert b['provenance']['freeze']==a['freeze']==digest(args.out/'freeze.json')
    for name,H in b['provenance']['code'].items():assert digest(HERE/name)==H
    head=dict(boundary=digest(args.out/'boundary_freeze.json'),target=h)
    dest=args.out/'boundary_summary.json'
    if dest.exists():raise FileExistsError(dest)
    root=args.out/'blocks'/'boundary'
    root.mkdir(exist_ok=True,parents=True)
    x,y=[load_stage(p,args.panel)[0] for p in (args.source,args.target)]
    for j,key in enumerate(KEYS):
        case=f['cases'][j]
        m,pool,target,idhash=inputs(args,case,j,x,y)
        pred={form:materialize(pool,m,case,form)[0] for form in ('raw','step')}
        file=args.out/'private'/('allocation_'+key+'.npz')
        assert digest(file)==a['cases'][j]['private_hash']
        opt=dict(np.load(file))
        arms={n:(opt[n] if n in opt else m[n]) for n in B_ARMS}
        for r in b['cases'][3*j:3*j+3]:
            h0=r['block']
            assert r['key']==key
            tmpfile=args.out/'private'/'boundaries'/f'{key}_{h0}.npz'
            assert digest(tmpfile)==r['private_hash']
            v=dict(np.load(tmpfile))
            z=project(pool,v['v'],v['center'])
            zt=project(target,v['v'],v['center'])
            for k in WIDTHS:
                path=root/f'{key}_{h0}_{k}.json'
                if path.exists():
                    old=read(path)
                    assert old['provenance']==head and old['target_indices']==idhash
                    continue
                centers=v['k'+str(k)]
                g=cdist(z,centers,'sqeuclidean').argmin(1)
                gt=cdist(zt,centers,'sqeuclidean').argmin(1)
                results=compare(pred,arms,g,gt,target,k)
                tmp=path.with_suffix('.tmp')
                save(tmp,dict(provenance=head,target_indices=idhash,key=key,block=h0,k=k,**results))
                tmp.replace(path)
                print('Scored',key,h0,k,flush=True)
        del pred
    cases=[read(root/f'{key}_{h0}_{k}.json') for key in KEYS for h0 in range(3) for k in WIDTHS]
    table=[]
    for item in cases:
        for row in item.pop('rows'):
            table.append(dict(split=item['key'],block=item['block'],k=item['k'],**row))
    csv_write(args.out/'boundary_records.csv',table)
    save(args.out/'boundary_counts.json',dict(provenance=head,cases=cases))
    summary=boundary_summary(args.out)
    save(dest,summary)
    print(summary['counts_out_of_five'],flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='job',required=True)
    for name,flags in [('fit',['early']),('score',['source','target'])]:
        p=sub.add_parser(name)
        for flag in ['out','panel',*flags]:p.add_argument('--'+flag,required=True,type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        (fit if args.job=='fit' else evaluate)(args)
