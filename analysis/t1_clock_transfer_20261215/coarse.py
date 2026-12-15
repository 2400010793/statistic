"""Coarse predictor and 256 scrambled-label ranking controls, defined in coarse_plan.md."""
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from sklearn.cluster import KMeans
from research import (HERE, NTRAIN, SEED, POOLS, K, save, read, digest, classifier, score, auc, select,
                      project, load_stage, bracket, ker, self_u, mean_x)
from mechanism import cache_verify, conditional_u, coin_u, aggregates, cov_w
from sensitivity import u_arms, perm

SCRAMBLE=list(range(26122001,26122257))


def model_path(out,key):
    return out/'private'/('fit.npz' if key=='main' else 'variants/'+key+'.npz')


def settings(out):
    f=read(out/'freeze.json')
    assert digest(model_path(out,'main'))==f['frozen']['private/fit.npz']
    yield dict(key='main',offset=0,pca_seed=SEED,bw=f['bandwidth_sq'])
    cases=read(out/'sensitivity_freeze.json')['cases']
    for c in cases:
        if c['mode']=='split':
            assert digest(model_path(out,c['key']))==c['file_sha']
            yield c


def early(args):
    out=args.out
    loc=out/'private'/'coarse'
    loc.mkdir(parents=True,exist_ok=False)
    f=read(out/'freeze.json')
    assert digest(args.panel)==f['inputs'][args.panel.name] and digest(args.stage8)==f['inputs'][args.stage8.name]
    d=np.load(out/'design.npz')
    assert digest(out/'design.npz')==f['frozen']['design.npz']
    x8=load_stage(args.stage8,args.panel)[0]
    batches=[]
    for m in settings(out):
        key=m['key']
        a=np.load(model_path(out,key))
        if key=='main':
            z8=a['z8'][d['idx8']]
            z9=a['z9'][d['idx9']]
        else:
            z8=project(x8,a['v'],a['ctr'])[perm(x8.shape[0],8,m['offset'])]
            z9=a['z9']
        km=KMeans(K,random_state=m['pca_seed'],n_init=10).fit(np.r_[z8[:1500],z9[:1500]])
        g8,g9=km.predict(z8),km.predict(z9)
        if key=='main':
            assert np.array_equal(g9,a['g9'][d['idx9']]) and np.array_equal(g8,a['g8'][d['idx8']])
        train8=np.bincount(g8[:NTRAIN],minlength=K)
        train9=np.bincount(g9[:NTRAIN],minlength=K)
        trend=np.log((train9+.5)/(train8+.5))
        s8,s9=trend[g8[NTRAIN:]],trend[g9[NTRAIN:]]
        hi,lo=select(d['pairs'],s9)
        assert all(len(set(k))==2000 for k in hi)
        path=loc/(key+'.npz')
        np.savez_compressed(path,g9=g9[NTRAIN:],centers=km.cluster_centers_,score=s9,high=hi,low=lo)
        batches.append(dict(key=key,sha=digest(path),offset=m['offset'],band=m['bw'],direction=trend,
            n8=train8,n9=train9,early_auc=auc(s8,s9),
            equal_fraction=(s9[d['pairs'][:,:,0]]==s9[d['pairs'][:,:,1]]).mean()))
        print('Coarse early',key,batches[-1]['early_auc'],flush=True)
        if key!='main':continue
        train=np.r_[z8[:NTRAIN],z9[:NTRAIN]]
        coefs=[];aearly=[]
        for seed in SCRAMBLE:
            idx=np.random.default_rng(seed).permutation(2*NTRAIN)
            beta=classifier(train[idx[:NTRAIN]],train[idx[NTRAIN:]])
            coefs.append(beta)
            aearly.append(auc(score(z8[NTRAIN:],beta),score(z9[NTRAIN:],beta)))
        np.savez(loc/'scramble.npz',coefs=np.stack(coefs),early=aearly)
    save(out/'coarse_freeze.json',dict(cases=batches,scramble_sha=digest(loc/'scramble.npz'),
        scramble_seeds=SCRAMBLE,early_freeze=digest(out/'freeze.json'),variants_sha=digest(out/'sensitivity_freeze.json'),
        code={s:digest(HERE/s) for s in ('coarse_plan.md','coarse.py','research.py','mechanism.py','sensitivity.py')}))


def matched(kk,cy,yy,pairs,g9,selected):
    vals=[]
    for seed,pool,sel in zip(POOLS,pairs,selected):
        idx=pool.ravel()
        kernel=kk[np.ix_(idx,idx)]
        x=cy[idx]
        c=coin_u(kernel,x,yy)
        nn=np.bincount(g9[sel],minlength=K)
        m=conditional_u(kernel,x,yy,g9[idx],nn)
        h=self_u(kk[np.ix_(sel,sel)])-2*cy[sel].mean()+yy
        vals.append([c,m,h])
    a,b,c=np.mean(vals,axis=0)
    return dict(coin=a,matched_count=b,clock=c,retained=(a-b)/(a-c),triples=vals)


def scramble_reference(z9,zt,kk,ca,ya,fit,lab,r):
    coefs=lab['coefs']
    f=z9@coefs[:,:-1].T+coefs[:,-1]
    y=zt@coefs[:,:-1].T+coefs[:,-1]
    wc=2*(rankdata(f,method='average',axis=0)-1)/(len(z9)*(len(z9)-1))
    np.testing.assert_allclose(wc.sum(0),1,atol=1e-10)
    cv=np.cov(zt.T,ddof=0)
    weights=np.column_stack([fit['w'][0],fit['w'][1],wc])
    ms=(weights*(kk@weights)).sum(0)-2*ca@weights+ya
    cs=np.array([np.linalg.norm(cov_w(z9,u)-cv)/np.linalg.norm(cv) for u in weights.T])
    np.testing.assert_allclose(ms[:2],[r['population']['kernel'][k] for k in ('random','later')])
    delta=1-ms/ms[0]
    cost=cs/cs[0]-1
    records=[dict(seed=s,early=ea,transfer=auc(f[:,i],y[:,i]),mmd_v=ms[i+2],cov_rel=cs[i+2],
                  mmd_drop=delta[i+2],cov_cost=cost[i+2]) for i,(s,ea) in enumerate(zip(SCRAMBLE,lab['early']))]
    q=[.05,.25,.5,.75,.95]
    quant={k:np.quantile([a[k] for a in records],q) for k in
           ['early','transfer','mmd_drop','cov_cost','mmd_v','cov_rel']}
    better=delta[2:]>=delta[1]
    return dict(n=len(records),unshuffled_mmd_drop=delta[1],unshuffled_cov_cost=cost[1],
                matched_or_better=int(better.sum()),
                both_matched_or_better=int((better&(cost[2:]<=cost[1])).sum()),
                improves_random=int((delta[2:]>0).sum()),quantiles=q,permuted=quant,records=records)


def evaluate(args):
    out=args.out
    dest=out/'coarse.json'
    if dest.exists():raise FileExistsError(dest)
    table=read(out/'coarse_freeze.json')
    for fn,h in table['code'].items():assert digest(HERE/fn)==h,fn
    assert digest(out/'freeze.json')==table['early_freeze']
    assert digest(out/'sensitivity_freeze.json')==table['variants_sha']
    f,r=cache_verify(out)
    loc=out/'private'/'coarse'
    assert digest(loc/'scramble.npz')==table['scramble_sha']
    assert digest(args.panel)==f['inputs'][args.panel.name]
    assert digest(args.source)==f['inputs'][args.source.name] and digest(args.target)==r['target_hash']
    d=np.load(out/'design.npz')
    y=load_stage(args.target,args.panel)[0]
    x=load_stage(args.source,args.panel)[0][d['idx9'][NTRAIN:]]
    records=[]
    for m in table['cases']:
        key=m['key']
        path=loc/(key+'.npz')
        assert digest(path)==m['sha']
        h=np.load(path)
        fit=np.load(model_path(out,key))
        order=perm(y.shape[0],10,m['offset'])[NTRAIN:]
        if key=='main':
            z9=fit['z9'][d['idx9'][NTRAIN:]]
            yt=project(y,fit['pca'],fit['center'])[order]
            high=d['later']
        else:
            z9=fit['z9'][NTRAIN:]
            yt=project(y,fit['v'],fit['ctr'])[order]
            high=fit['high']
        gt=cdist(yt,h['centers'],'sqeuclidean').argmin(1)
        g9=h['g9']
        b=m['band']
        choices={'random':d['random'],'clock':high,'coarse':h['high'],'reverse_coarse':h['low']}
        arms=u_arms(z9,yt,b,choices)
        freq=np.bincount(gt,minlength=K)/len(gt)
        for arm,idx in choices.items():
            tv=np.array([abs(np.bincount(g9[s],minlength=K)/len(s)-freq).sum()/2 for s in idx])
            arms[arm]['tv']=tv.mean()
            arms[arm]['tv_by_pool']=tv
        if key=='main':
            kk,cy,yy,ca,ya=aggregates(z9,yt,b)
            noisy=scramble_reference(z9,yt,kk,ca,ya,fit,np.load(loc/'scramble.npz'),r)
            print('Shuffled reached real gain',noisy['matched_or_better'],'/',noisy['n'],flush=True)
            mu=mean_x(y[order])
            for arm,idx in choices.items():
                err=np.array([np.sqrt(np.mean((mean_x(x[s])-mu)**2)) for s in idx])
                arms[arm]['rmse']=err.mean()
                arms[arm]['rmse_by_pool']=err
            wt=bracket(h['score'])[1]
            cov=np.cov(yt.T,ddof=0)
            coarse_v=dict(mmd_v=wt@kk@wt-2*ca@wt+ya,cov_rel=np.linalg.norm(cov_w(z9,wt)-cov)/np.linalg.norm(cov),
                     rmse=np.sqrt(np.mean((x.T@wt-mu)**2)),group=np.bincount(g9,weights=wt,minlength=K))
            coarse_v['tv']=abs(coarse_v['group']-freq).sum()/2
        else:
            kk=ker(z9,z9,b)
            cy=np.zeros(len(z9))
            yy=0.
            for block in yt[:6000].reshape(3,2000,20):
                cy+=ker(z9,block,b).mean(axis=1)/3
                yy+=self_u(ker(block,block,b))/3
        cond=matched(kk,cy,yy,d['pairs'],g9,high)
        np.testing.assert_allclose(cond['clock'],arms['clock']['mmd2'],atol=1e-12)
        gain=arms['clock']['relative_drop']
        coarse=arms['coarse']['relative_drop']
        assert gain>0
        g=coarse>0 and coarse/gain>=.8
        records.append(dict(key=key,auc_early=m['early_auc'],auc_transfer=auc(h['score'],np.asarray(m['direction'])[gt]),
                           arms=arms,matched_clock=cond,coarse_ratio=coarse/gain,keeps_80pct=bool(g)))
        print(key,'coarse / clock gain',round(coarse/gain,3),'share by counts',round(cond['retained'],3),flush=True)
    count=sum(a['keeps_80pct'] for a in records)
    save(dest,dict(cases=records,coarse_all=coarse_v,keeps_80pct_count=count,passed=count>=4,
                  scramble=noisy,primary_sha=digest(out/'results.json'),freeze_sha=digest(out/'coarse_freeze.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='phase',required=True)
    for cmd,inputs in [('fit',['stage8']),('evaluate',['source','target'])]:
        p=sub.add_parser(cmd)
        for k in ['out','panel']+inputs:p.add_argument('--'+k,type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        (early if args.phase=='fit' else evaluate)(args)
