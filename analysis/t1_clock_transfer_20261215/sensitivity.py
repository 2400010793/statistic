"""Alternate train/test partitions and crossed, complementary gene panels."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from research import (P,NTRAIN,SEED,STAGES,POOLS,HERE,auc,classifier,read,save,project,score,select,load_stage,
                      digest,ker,self_u)
from mechanism import cache_verify


def panels(seed):
    u=np.random.default_rng(seed).permutation(P)
    a,b=np.array_split(u,2)
    assert not np.intersect1d(a,b).size and len(a)+len(b)==P
    return np.sort(a),np.sort(b)


def variants():
    for seed in range(26121701,26121704):
        for which in (0,1):
            yield dict(key='genes_%d_%d'%(seed,which),seed=seed,fold=which,offset=0,pca_seed=SEED,mode='genes')
    for i in range(1,5):
        yield dict(key='split_'+str(i),seed=26121500+i*100,fold=None,offset=i*100,pca_seed=SEED+i,mode='split')


def columns(m):
    return panels(m['seed'])[m['fold']] if m['mode']=='genes' else np.arange(P)


def perm(n,day,offset):return np.random.default_rng(26121500+offset+day).permutation(n)


def boundaries(out):
    return {s:digest(HERE/s) for s in ('sensitivity.py','followup_plan.md','research.py','mechanism.py')}


def early(args):
    out=args.out
    loc=out/'private'/'variants'
    loc.mkdir(parents=True,exist_ok=False)
    f=read(out/'freeze.json')
    assert digest(args.panel)==f['inputs'][args.panel.name]
    assert digest(out/'design.npz')==f['frozen']['design.npz']
    d=np.load(out/'design.npz')
    X=[]
    for stage in STAGES[:2]:
        file=args.early/(stage+'_RNA.h5ad')
        assert digest(file)==f['inputs'][file.name]
        X.append(load_stage(file,args.panel)[0])
    manifest=[]
    for m in variants():
        col=columns(m)
        ix=[perm(x.shape[0],j,m['offset']) for j,x in enumerate(X,8)]
        assert all(len(np.intersect1d(i[:NTRAIN],i[NTRAIN:]))==0 for i in ix)
        if m['mode']=='genes':
            for day,i in enumerate(ix,8):
                assert np.array_equal(i,d['idx'+str(day)])
        train=np.vstack([x[i[:1500]][:,col].toarray() for x,i in zip(X,ix)]).astype('f8')
        pc=PCA(20,svd_solver='randomized',random_state=m['pca_seed']).fit(train)
        v=np.zeros((P,20))
        v[col]=pc.components_.T
        ctr=pc.mean_@pc.components_.T
        z8,z9=[project(x,v,ctr)[i] for x,i in zip(X,ix)]
        beta=classifier(z8[:NTRAIN],z9[:NTRAIN])
        sc8,sc9=score(z8[NTRAIN:],beta),score(z9[NTRAIN:],beta)
        band=float(np.median(pdist(z9[:1000],'sqeuclidean')))
        high,low=select(d['pairs'],sc9)
        assert all(np.unique(arm).size==2000 for arm in high)
        path=loc/(m['key']+'.npz')
        np.savez(path,v=v,ctr=ctr,beta=beta,z9=z9,s9=sc9,high=high,low=low)
        manifest.append(dict(**m,file_sha=digest(path),early_auc=auc(sc8,sc9),n_columns=len(col),bw=band))
        del train,pc,z8,z9
        print('Early variant',m['key'],manifest[-1]['early_auc'],flush=True)
    save(out/'sensitivity_freeze.json',dict(code=boundaries(out),early_freeze=digest(out/'freeze.json'),
        cases=manifest))


def u_arms(x,y,bw,choices,include_cov=True):
    """Same held-out rows and U estimand as primary. Avoid a Gram matrix per selection."""
    source=ker(x,x,bw)
    cy=np.zeros(len(x))
    yy=0.
    for chunk in y[:6000].reshape(3,2000,-1):
        cy+=ker(x,chunk,bw).mean(axis=1)/3
        yy+=self_u(ker(chunk,chunk,bw))/3
    labels=list(choices)
    sels=np.concatenate([choices[n] for n in labels])
    n=sels.shape[1]
    flags=np.zeros((len(sels),len(x)))
    flags[np.arange(len(sels))[:,None],sels]=1.
    assert np.all(flags.sum(1)==n)
    dist=((flags@source*flags).sum(axis=1)-n)/(n*(n-1))-2*(flags@cy)/n+yy
    by_arm=dict(zip(labels,dist.reshape(len(labels),-1)))
    result={}
    if include_cov:
        cov=np.cov(y.T,ddof=1)
        cv_by={name:np.array([np.linalg.norm(np.cov(x[sel].T,ddof=1)-cov)/np.linalg.norm(cov)
                 for sel in choices[name]]) for name in labels}
    for name in labels:
        paired=1-by_arm[name]/by_arm['random']
        rec=dict(mmd2=by_arm[name].mean(),mmd2_by_pool=by_arm[name],relative_drop=paired.mean(),
                 lower_pools=int((paired>0).sum()))
        if include_cov:
            cost=cv_by[name]/cv_by['random']-1
            rec.update(cov_rel=cv_by[name].mean(),cov_rel_by_pool=cv_by[name],
                       cov_cost=cost.mean(),higher_cov_pools=int((cost>0).sum()))
        result[name]=rec
    return result


def metric_checks(out,f,r,d):
    fit=np.load(out/'private/fit.npz')
    val=np.load(out/'private/eval.npz')
    e=np.load(out/'eval_design.npz')
    u=fit['z9'][d['idx9']]
    v=val['z10'][e['idx10'][NTRAIN:]]
    axis=fit['coef'][:-1]
    axis=axis/np.linalg.norm(axis)
    choices={s:d[s] for s in ('random','later','earlier')}
    alt={}
    for name in ('primary','narrow','wide','score','orthogonal'):
        a,b=u,v
        bw=f['bandwidth_sq']
        if name in ['wide','narrow']:bw*=4 if name=='wide' else .25
        if name in ['score','orthogonal']:
            def transform(data):
                pr=(data@axis)[:,None]
                return pr if name=='score' else data-pr*axis[None,:]
            a,b=transform(u),transform(v)
            bw=float(np.median(pdist(a[:1000],'sqeuclidean')))
            if name=='orthogonal':
                assert np.max(abs(a@axis))<1e-11
        summaries=u_arms(a[NTRAIN:],b,bw,choices,include_cov=False)
        if name=='primary':
            for arm,m in summaries.items():
                np.testing.assert_allclose(m['mmd2_by_pool'],[row['mmd2'] for row in r['records']
                    if row['arm']==arm],rtol=0,atol=1e-12)
        alt[name]=dict(bw=bw,arms=summaries)
        print('Metric',name,summaries['later']['relative_drop'],flush=True)
    return alt


def evaluate(args):
    out=args.out
    dest=out/'sensitivity.json'
    if dest.exists():raise FileExistsError(dest)
    fm=read(out/'sensitivity_freeze.json')
    assert fm['code']==boundaries(out) and fm['early_freeze']==digest(out/'freeze.json')
    f,r=cache_verify(out)
    assert digest(args.target)==r['target_hash'] and digest(args.panel)==f['inputs'][args.panel.name]
    d=np.load(out/'design.npz')
    cache={}
    for m in fm['cases']:
        file=out/'private'/'variants'/(m['key']+'.npz')
        assert digest(file)==m['file_sha']
        cache[m['key']]=np.load(file,allow_pickle=False)
    alt=metric_checks(out,f,r,d)
    y=load_stage(args.target,args.panel)[0]
    projections={}
    res=[]
    for m in fm['cases']:
        a=cache[m['key']]
        order=perm(y.shape[0],10,m['offset'])
        assert not np.intersect1d(order[:NTRAIN],order[NTRAIN:]).size
        projections[m['key']]=project(y,a['v'],a['ctr'])[order]
    for m in fm['cases']:
        name=m['key']
        a=cache[name]
        b=projections[name]
        t=auc(a['s9'],score(b[NTRAIN:],a['beta']))
        refit=classifier(a['z9'][:NTRAIN],b[:NTRAIN])
        pos=auc(score(a['z9'][NTRAIN:],refit),score(b[NTRAIN:],refit))
        target=m
        if m['mode']=='genes':
            target=next(mm for mm in fm['cases'] if mm['mode']=='genes' and mm['seed']==m['seed']
                and mm['fold']!=m['fold'])
            assert not len(np.intersect1d(columns(m),columns(target)))
            assert len(columns(m))+len(columns(target))==P
            assert np.all(a['v'][columns(target)]==0) and np.all(cache[target['key']]['v'][columns(m)]==0)
        arms=dict(random=d['random'],later=a['high'],earlier=a['low'])
        results=u_arms(cache[target['key']]['z9'][NTRAIN:],projections[target['key']][NTRAIN:],target['bw'],arms)
        pred=results['later']
        gate=pred['relative_drop']>=.01 and pred['lower_pools']>=10 and pred['mmd2']<results['earlier']['mmd2']
        res.append(dict(case=name,mode=m['mode'],eval_case=target['key'],auc_early=m['early_auc'],
                    transfer=t,refit=pos,arms=results,forecast_gate=bool(gate)))
        print('Transfer',name,'on',target['key'],'AUC',*[round(z,4) for z in
            (m['early_auc'],t,pos)],'drop/cost',round(pred['relative_drop'],5),round(pred['cov_cost'],5),flush=True)
    save(dest,dict(manifest=digest(out/'sensitivity_freeze.json'),primary_sha=digest(out/'results.json'),
                   metric=alt,cases=res))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='phase',required=True)
    for command,data in [('fit','early'),('evaluate','target')]:
        q=sub.add_parser(command)
        for name in ('out','panel',data):q.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    with threadpool_limits(limits=2):
        (early if args.phase=='fit' else evaluate)(args)
