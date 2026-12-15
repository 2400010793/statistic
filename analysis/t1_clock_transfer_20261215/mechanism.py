"""Post-result controls for clock transfer. No target information selects any row."""
from pathlib import Path
from itertools import combinations,product
from collections import Counter
import argparse
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from research import HERE, POOLS, SEED, NTRAIN, K, read, save, digest, auc, ker, self_u, load_stage, mean_x


def cache_verify(out):
    f=read(out/'freeze.json')
    r=read(out/'results.json')
    assert digest(out/'freeze.json')==r['freeze_sha']
    assert digest(out/'eval_design.npz')==r['eval_design']
    for fn,h in f['code'].items():assert digest(HERE/fn)==h,fn
    for fn,h in f['frozen'].items():assert digest(out/fn)==h,fn
    assert digest(HERE/'evaluate.py')==r['eval_code']
    return f,r


def evaluate_set(kk,cy,yy,chosen):
    return self_u(kk[np.ix_(chosen,chosen)])-2*cy[chosen].mean()+yy


def conditional_u(k,cross,target,groups,counts):
    """Exact expectation of the off-diagonal two-sample statistic, stratified SRS."""
    m=np.bincount(groups,minlength=len(counts))
    assert np.all((counts>=0)&(counts<=m)) and counts.sum()>1
    # Pair inclusion probabilities for ordered distinct rows.
    n=counts.sum()
    pi=counts/np.maximum(1,m)
    pair_pi=pi[:,None]*pi[None,:]
    np.fill_diagonal(pair_pi,counts*(counts-1)/np.maximum(m*(m-1),1))
    cat=np.eye(len(m))[groups]
    sums=cat.T@k@cat
    sums[np.diag_indices(len(m))]-=np.bincount(groups,weights=np.diag(k),minlength=len(m))
    return np.sum(sums*pair_pi)/(n*(n-1))-2*(pi[groups]@cross)/n+target


def coin_u(k,cross,target):
    """One fair coin per adjacent pair. Inclusion of both members is impossible."""
    n=len(k)//2
    assert len(k)==2*n and n>1
    same_pair=k[np.arange(0,2*n,2),np.arange(1,2*n,2)].sum()
    return (k.sum()-np.trace(k)-2*same_pair)*.25/(n*(n-1))-2*cross.mean()+target


def tiny_test():
    rng=np.random.default_rng(1701)
    a,b=rng.normal(size=(8,3)),rng.normal(size=(4,3))
    k=ker(a,a,2); cy=ker(a,b,2).mean(1);yy=self_u(ker(b,b,2))
    g=np.array([0,0,0,1,2,2,4,4])
    n=np.array([2,1,0,0,1])
    config=[list(combinations(np.flatnonzero(g==j),cnt)) for j,cnt in enumerate(n)]
    exact=np.mean([evaluate_set(k,cy,yy,np.array(sum(idx,()))) for idx in product(*config)])
    analytic=conditional_u(k,cy,yy,g,n)
    coin=np.mean([evaluate_set(k,cy,yy,np.array(choice)) for choice in
        product(*(range(j,j+2) for j in range(0,8,2)))])
    analytic_coin=coin_u(k,cy,yy)
    np.testing.assert_allclose([analytic,analytic_coin],[exact,coin],atol=1e-13,rtol=0)
    return dict(stratified=exact,derived=analytic,coin=coin,derived_coin=analytic_coin)


def aggregates(z9,zt,bw):
    """Source kernel and target row means for U (3 batches) and V (all rows)."""
    kk=ker(z9,z9,bw)
    short=zt[:6000].reshape(3,2000,-1)
    yy=np.mean([self_u(ker(block,block,bw)) for block in short])
    ca=np.zeros(len(z9));cu=np.zeros(len(z9));ya=0.
    for i in range(0,len(zt),400):
        block=zt[i:i+400]
        ck=ker(z9,block,bw).sum(1)
        ca+=ck/len(zt)
        if i<6000:cu+=ck/6000
        ya+=ker(zt,block,bw).sum()/len(zt)**2
    return kk,cu,yy,ca,ya


def placebo(d,g9,kk,cu,yy,r):
    rows=[]
    for i,seed in enumerate(POOLS):
        pool=d['pairs'][i].ravel()
        k=kk[np.ix_(pool,pool)]
        cy=cu[pool]
        g=g9[pool]
        counts=np.bincount(g9[d['later'][i]],minlength=K)
        assert counts.sum()==2000
        matched=conditional_u(k,cy,yy,g,counts)
        coin=coin_u(k,cy,yy)
        measures={arm:evaluate_set(kk,cu,yy,d[arm][i]) for arm in ('random','random_b','later','earlier')}
        for arm,m in measures.items():
            other=next(a['mmd2'] for a in r['records'] if a['arm']==arm and a['seed']==seed)
            np.testing.assert_allclose(m,other,rtol=0,atol=1e-11)
        rows.append(dict(seed=seed,coin=coin,counts_only=matched,counts=counts,
                         available=np.bincount(g,minlength=K),**measures))
        if i==0:
            rng=np.random.default_rng(26121901)
            candidates=[np.flatnonzero(g==j) for j in range(K)]
            sim=[]
            for rep in range(128):
                idx=np.concatenate([rng.choice(c,num,replace=False) for c,num in zip(candidates,counts)])
                assert np.array_equal(np.bincount(g[idx],minlength=K),counts) and len(np.unique(idx))==2000
                sim.append(evaluate_set(k,cy,yy,idx))
            mc=dict(seed=26121901,draws=len(sim),batch=seed,analytic=matched,mean=np.mean(sim),
                    mc_se=np.std(sim,ddof=1)/np.sqrt(len(sim)),sd=np.std(sim,ddof=1))
            assert abs(mc['analytic']-mc['mean'])<5*mc['mc_se']
    modes=('coin','counts_only','random','random_b','later','earlier')
    arr={name:np.array([q[name] for q in rows]) for name in modes}
    avg={name:v.mean() for name,v in arr.items()}
    gain=avg['coin']-avg['later']
    assert gain>0
    share=(avg['coin']-avg['counts_only'])/gain
    return dict(records=rows,means=avg,identity_shuffle_mc=mc,share_retained=share,
        majority_by_counts=bool(share>=.5),
        counts_beat_later=int(np.sum(arr['counts_only']<arr['later'])),
        counts_beat_coin=int(np.sum(arr['counts_only']<arr['coin'])),
        change_relative_coin={key:np.mean(1-val/arr['coin']) for key,val in arr.items()})


def cov_w(z,w):
    xc=z-w@z
    return (xc*w[:,None]).T@xc


def weights_factorial(g,base,late,n_group):
    q0=np.bincount(g,weights=base,minlength=n_group)
    q1=np.bincount(g,weights=late,minlength=n_group)
    assert q0.min()>0 and q1.min()>0
    mix=base*(q1/q0)[g]
    within=late*(q0/q1)[g]
    np.testing.assert_allclose(np.bincount(g,weights=within),q0,atol=1e-12)
    np.testing.assert_allclose(np.bincount(g,weights=mix),q1,atol=1e-12)
    return dict(base=base,mix=mix,within=within,both=late)


def factorial(z9,zt,g9,gt,weights,kk,ca,ya,n_group,source=None,target_mean=None):
    target=np.cov(zt.T,ddof=0)
    freq=np.bincount(gt,minlength=n_group)/len(gt)
    wts=weights_factorial(g9,*weights[:2],n_group)
    cells={}
    for name,w in wts.items():
        assert abs(w.sum()-1)<1e-11 and w.min()>=0
        group=np.bincount(g9,weights=w,minlength=n_group)
        stats=dict(mmd_v=w@kk@w-2*w@ca+ya,
            cov_rel=np.linalg.norm(cov_w(z9,w)-target)/np.linalg.norm(target),
            tv=abs(group-freq).sum()*.5)
        if source is not None:
            stats['rmse']=np.sqrt(np.mean((source.T@w-target_mean)**2))
        cells[name]=stats
    factor={}
    for metric in cells['base']:
        b,m,w,l=[cells[n][metric] for n in ('base','mix','within','both')]
        mix=(b-m+w-l)*.5
        within=(b-w+m-l)*.5
        np.testing.assert_allclose(mix+within,b-l,atol=1e-14)
        factor[metric]=dict(total_reduction=b-l,number_reduction=mix,identity_reduction=within,
            number_share=mix/(b-l) if abs(b-l)>1e-10 else None,ratio_mixture_alone=(b-m)/(b-l) if abs(b-l)>1e-10 else None)
    return dict(cells=cells,equal_order_contributions=factor)

def composition(r,z9,zt,g9,gt,ann9,annt,a,b,weights):
    raw=r['auc']['gene']['transfer']
    t=np.array(raw['all_pairs'])
    src=np.bincount(g9,minlength=K)/len(g9)
    target=np.bincount(gt,minlength=K)/len(gt)
    selected=np.bincount(g9,weights=weights[1],minlength=K)
    vs_random=src@t
    diff=(target-src)*(vs_random-.5)
    same=src@vs_random
    np.testing.assert_allclose([same,vs_random@target,same+diff.sum()],
        [raw['marginal_at_origin_mix'],raw['auc'],raw['auc']],atol=1e-12)
    cells=[]
    for k in range(K):
        cnt9=Counter(ann9[g9==k].tolist())
        cnt10=Counter(annt[gt==k].tolist())
        cells.append(dict(cluster=k,source=src[k],target=target[k],picked=selected[k],
                    source_top=cnt9.most_common(2),target_top=cnt10.most_common(2),
                    source_blood=cnt9['Blood'],target_blood=cnt10['Blood'],
                    auc_vs_all_source=vs_random[k],auc_vs_same_source=t[k,k],auc_contribution=diff[k],
                    source_logit_mean=a[g9==k].mean(),target_logit_mean=b[gt==k].mean(),
                    tv_reduction=.5*(abs(src[k]-target[k])-abs(selected[k]-target[k]))))
    drops={}
    for key,mask9,maskt in [('none',g9>=0,gt>=0),('cluster0',g9!=0,gt!=0),
                            ('blood',ann9!='Blood',annt!='Blood')]:
        cs=np.cov(zt[maskt].T,ddof=0)
        out={}
        for lab,sw in zip(['base','later','earlier'],weights):
            w=sw[mask9]/sw[mask9].sum()
            out[lab]=np.linalg.norm(cov_w(z9[mask9],w)-cs)/np.linalg.norm(cs)
        drops[key]=dict(n_source=int(mask9.sum()),n_target=int(maskt.sum()),
                        auc=auc(a[mask9],b[maskt]),cov_rel=out,
                        relative_cov_cost=out['later']/out['base']-1)
    return dict(observed=raw['auc'],same_composition=same,shift=diff.sum(),clusters=cells,omit=drops)


def main(args):
    out=args.out
    dest=out/'mechanism.json'
    if dest.exists():raise FileExistsError(dest)
    f,r=cache_verify(out)
    assert digest(args.panel)==f['inputs'][args.panel.name]
    assert digest(args.source)==f['inputs'][args.source.name] and digest(args.target)==r['target_hash']
    d=np.load(out/'design.npz')
    e=np.load(out/'eval_design.npz')
    p=np.load(out/'private/fit.npz')
    t=np.load(out/'private/eval.npz')
    i8,i9,it=d['idx8'][NTRAIN:],d['idx9'][NTRAIN:],e['idx10'][NTRAIN:]
    g9,gt=e['g9'],e['g10']
    z9,zt=p['z9'][i9],t['z10'][it]
    w=p['w']
    comp=composition(r,z9,zt,g9,gt,p['a9'][i9],t['a10'][it],p['s9'],t['early_gene10'],w)
    tiny=tiny_test()
    print('AUC observed / balanced',comp['observed'],comp['same_composition'],flush=True)
    kk,cu,yy,ca,ya=aggregates(z9,zt,f['bandwidth_sq'])
    shuffle=placebo(d,g9,kk,cu,yy,r)
    print('Counts only',shuffle['means'],'fraction',shuffle['share_retained'],flush=True)
    x=load_stage(args.source,args.panel)[0][i9]
    target_mu=mean_x(load_stage(args.target,args.panel)[0][it])
    central=factorial(z9,zt,g9,gt,w,kk,ca,ya,K,x,target_mu)
    for key,label in [('base','random'),('both','later')]:
        v=r['population']['all_rows'][label]
        for metric,stat in central['cells'][key].items():
            q='population_covariance_rel' if metric=='cov_rel' else metric
            np.testing.assert_allclose(stat,v[q],atol=1e-11,rtol=0)
    print('Factorial',central['cells'],flush=True)
    train=np.concatenate([p['z8'][d['idx8'][:1500]],p['z9'][d['idx9'][:1500]]])
    sens=[]
    for n in [8,12,16]:
        for sd in range(SEED,SEED+3):
            km=KMeans(n,n_init=10,random_state=sd).fit(train)
            u,v=km.predict(z9),km.predict(zt)
            if n==K and sd==SEED:assert np.array_equal(u,g9) and np.array_equal(v,gt)
            audit=factorial(z9,zt,u,v,w,kk,ca,ya,n)
            sens.append(dict(k=n,seed=sd,min_n9=np.bincount(u).min(),min_nt=np.bincount(v).min(),**audit))
    save(dest,dict(code={s:digest(HERE/s) for s in ('followup_plan.md','mechanism.py')},
        main_sha=digest(out/'results.json'),enumerated=tiny,conditional=shuffle,
        marginal=central,partitions=sens,composition=comp))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('out','source','target','panel'):parser.add_argument('--'+key,type=Path,required=True)
    with threadpool_limits(limits=2):
        main(parser.parse_args())
