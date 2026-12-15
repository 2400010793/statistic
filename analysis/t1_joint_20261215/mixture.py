"""Empirical mixtures with exact kernel and second-moment summaries, diagnostic only."""
from time import monotonic

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from summarize import csv_write
from evaluate import cli, check_freeze, inputs
from joint_common import (HERE, KEYS, K, POOLS, digest, read, save, project, load_stage)
from measure import Gram
from mixture_stats import ARMS, SPACES, METRICS, SCORES, summarize_mixture


def blocks(X,g,G,bw,gram,chunk=1100):
    """Summarize two empirical mixtures. No feature-by-feature covariance is formed."""
    count=np.bincount(g,minlength=G)
    assert count.min()>0 and G==len(count)
    W=sparse.csr_matrix((1./count[g],(g,np.arange(len(g)))),shape=(G,len(g)))
    mu=W@X
    if sparse.issparse(X):
        diag=np.add.reduceat(np.square(X.data,dtype='f8'),X.indptr[:-1])
        mu=mu.toarray()
    else:
        diag=np.einsum('ij,ij->i',X,X)
    v=X@mu.T
    dot=mu@mu.T
    # Third-order array B[g,j,k] = E_{x in g}[(x' mu_j)(x' mu_k)].
    B=np.asarray([v[g==i].T@v[g==i]/count[i] for i in range(G)])
    sqr=np.zeros((G,G))
    rbf=np.zeros((G,G))
    for i in range(0,len(g),chunk):
        ii=slice(i,i+chunk)
        wi=W[:,ii]
        left=X[ii]
        for j in range(0,i+1,chunk):
            jj=slice(j,j+chunk)
            wj=W[:,jj]
            A=gram(left,left if i==j else X[jj])
            d=np.maximum(diag[ii,None]+diag[None,jj]-2*A,0)
            for T,c in ((sqr,A**2),(rbf,np.exp(d*(-.5/bw)))):
                block=(wj@(wi@c).T).T
                T+=block if i==j else block+block.T
    return dict(dot=dot,B=B,sqr=sqr,rbf=rbf,dim=X.shape[1])


def inner(s,q,r):
    """Inner products in RKHS, in covariance matrix space and in mean space."""
    qr=q@s['dot']@r
    var=q@s['sqr']@r-np.einsum('i,ijk,j,k',q,s['B'],r,r)
    var-=np.einsum('i,ijk,j,k',r,s['B'],q,q)
    var+=qr**2
    return np.array([q@s['rbf']@r,var,qr/s['dim']])


def loss(s,q,r):
    return inner(s,q,q)+inner(s,r,r)-2*inner(s,q,r)


def fixture(backend):
    rng=np.random.default_rng(20261215)
    g=np.repeat(np.arange(6),[5,3,2,4,6,7])
    X=rng.normal(size=(len(g),131))
    X[rng.uniform(size=X.shape)<.6]=0.
    bw=123.4
    w=np.array([.25,.5,.25,0.,0.,0.])
    u=np.array([0.,0.,0.,.15,.5,.35])
    def direct(q):
        a=q[g]/np.bincount(g)[g]
        mu=a@X
        return a,mu,((X-mu).T*a)@(X-mu)
    a,m,c=direct(w)
    b,n,d=direct(u)
    kernel=np.exp(-cdist(X,X,'sqeuclidean')/(2*bw))
    truth=np.array([(a-b)@kernel@(a-b),np.sum((c-d)**2),np.mean((m-n)**2)])
    errors=[]
    for A in [X,sparse.csr_matrix(X)]:
        s=blocks(A,g,6,bw,Gram(backend),chunk=8)
        calc=loss(s,w,u)
        np.testing.assert_allclose(calc,truth,rtol=1e-11,atol=1e-11)
        errors.append(np.abs(calc-truth)/np.maximum(1,truth))
    return np.max(errors,axis=0)


def values(s,p,q):
    z=np.zeros_like(p)
    src=np.r_[q,z]
    tgt=np.r_[z,q]
    oracle=np.r_[p,z]
    goal=np.r_[z,p]
    scale=np.array([1.,inner(s,goal,goal)[1],1.])
    interaction=2*(inner(s,src,oracle)-inner(s,src,goal)-inner(s,oracle,oracle)+inner(s,oracle,goal))
    scores=[loss(s,src,goal),loss(s,src,oracle),loss(s,tgt,goal),interaction,loss(s,oracle,goal)]
    np.testing.assert_allclose(scores[0],scores[1]+scores[3]+scores[4],rtol=1e-10,atol=1e-10)
    return {m+'_'+label:row[j]/scale[j] for label,row in zip(SCORES,scores)
             for j,m in enumerate(METRICS)}


def main(args):
    if not __debug__:raise RuntimeError('Assertions required')
    f,target=check_freeze(args)
    a=read(args.out/'allocation_freeze.json')
    assert digest(args.out/'freeze.json')==a['freeze']
    root=args.out/'blocks'/'mixture'
    root.mkdir(parents=True,exist_ok=True)
    out=args.out/'mixture_summary.json'
    if out.exists():raise FileExistsError(out)
    inputs_hash={name:digest(HERE/name) for name in (
               'measure.py','evaluate.py','mixture.py','mixture_stats.py','robustness_plan.md')}
    head=dict(allocation=digest(args.out/'allocation_freeze.json'),freeze=a['freeze'],
              code=inputs_hash,target=target,backend=args.backend)
    audit=fixture(args.backend)
    x,y=[load_stage(p,args.panel)[0] for p in (args.source,args.target)]
    collected=[]
    t0=monotonic()
    for j,key in enumerate(KEYS):
        case=f['cases'][j]
        m,pool,truth,ids=inputs(args,case,j,x,y)
        z=project(pool,m['v'],m['ctr'])
        zt=project(truth,m['v'],m['ctr'])
        gt=cdist(zt,m['centers'],'sqeuclidean').argmin(1)
        g=np.r_[m['g'],K+gt]
        p=np.bincount(gt,minlength=K)/len(gt)
        assert np.all(p>0)
        for sp in SPACES:
            path=root/f'{key}_{sp}.json'
            if path.exists():
                prior=read(path)
                assert prior['provenance']==head and prior['indices']==ids
                collected+=prior['rows']
                continue
            A=np.vstack([z,zt]) if sp=='pca' else sparse.vstack([pool,truth],format='csr')
            mat=blocks(A,g,2*K,case['band' if sp=='pca' else 'band_full'],Gram(args.backend))
            del A
            rows=[]
            for arm in ARMS:
                for i,seed in enumerate(POOLS):
                    counts=(case['selection'][arm]['counts'][i] if arm in case['selection'] else
                            a['cases'][j]['batches'][i][arm]['counts'])
                    q=np.asarray(counts)/2000
                    assert abs(q.sum()-1)<1e-12
                    rows.append(dict(split=key,seed=seed,space=sp,sample=arm,
                                     tv=np.sum(abs(q-p))/2,**values(mat,p,q)))
            tmp=path.with_suffix('.tmp')
            save(tmp,dict(provenance=head,indices=ids,rows=rows))
            tmp.replace(path)
            collected+=rows
            print(key,sp,round(monotonic()-t0,1),flush=True)
    csv_write(args.out/'mixture_records.csv',collected)
    summary=summarize_mixture(args.out)
    save(out,dict(provenance=head,direct_errors=audit,results=summary))
    for key,item in summary['gene'].items():
        print(key,{m:d['all_negative'] for m,d in item.items()},flush=True)


if __name__=='__main__':
    p=cli(__doc__)
    p.add_argument('--backend',choices=['accelerate','numpy'],default='numpy')
    with threadpool_limits(limits=3):main(p.parse_args())
