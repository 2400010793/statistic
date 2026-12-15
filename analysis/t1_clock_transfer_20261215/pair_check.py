"""Preserve original pairs and every inter-cluster win count. This is a selection diagnostic."""
from pathlib import Path
from itertools import combinations, product
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from research import (HERE,POOLS,K,NTRAIN,read,save,digest,load_stage,project,ker,self_u)
from mechanism import cache_verify,evaluate_set
from coarse import model_path
from sensitivity import perm


def strata(pairs,g,winners):
    left,right=pairs.T
    assert np.all((winners==left)|(winners==right))
    assert np.unique(pairs).size==pairs.size
    flip=g[left]>g[right]
    a=np.where(flip,right,left)
    b=np.where(flip,left,right)
    ids=g[a]*K+g[b]
    for code in np.unique(ids):
        idx=np.flatnonzero(ids==code)
        same=(code//K==code%K)
        yield a[idx],b[idx],None if same else int(np.sum(winners[idx]==a[idx]))


def analytic(k,cy,yy,pairs,g,winners):
    strata_list=list(strata(pairs,g,winners))
    q=np.zeros(len(k))
    noise=0.
    switches=0.
    possible=0
    m=len(winners)
    for a,b,w in strata_list:
        size=len(a)
        p=.5 if w is None else w/size
        mix=p*(1-p)
        q[a]=p
        q[b]=1-p
        if mix==0:continue
        possible+=size
        switches+=2*mix*size
        # X = sum phi(b_i) + sum Z_i (phi(a_i)-phi(b_i)).
        # Within-group pairs have independent coin flips.
        # For mixed groups, Cov(Z_i,Z_j) = -p(1-p)/(size-1) on the same unordered group pair.
        trace=(k[a,a]+k[b,b]-2*k[a,b]).sum()
        noise+=mix*trace
        if w is not None:
            assert size>1
            block=(k[np.ix_(a,a)].sum()+k[np.ix_(b,b)].sum()-2*k[np.ix_(a,b)].sum())
            noise-=mix*(block-trace)/(size-1)
    assert abs(q.sum()-m)<1e-10
    assert np.allclose(q[pairs].sum(axis=1),1)
    assert np.allclose(np.bincount(g,weights=q,minlength=K),np.bincount(g[winners],minlength=K))
    xx=(q@k@q+noise-q@np.diag(k))/(m*(m-1))
    return dict(mmd_u=xx+yy-2*(cy@q)/m,expected_switches=switches,possible_pairs=possible,
                strata_n=len(strata_list),variance_correction=noise/(m*(m-1)))


def draw(rng,parts):
    chosen=[]
    for a,b,w in parts:
        if w is None:
            choose=rng.integers(2,size=len(a)).astype(bool)
        else:
            choose=np.zeros(len(a),dtype=bool)
            choose[rng.choice(len(a),w,replace=False)]=True
        chosen.extend(np.where(choose,a,b))
    return np.array(chosen)


def assert_valid(idx,pairs,g,original):
    assert len(np.unique(idx))==len(original)
    flag=np.zeros(len(g),bool)
    flag[idx]=True
    assert np.all(flag[pairs].sum(1)==1)
    order=np.where(flag[pairs[:,0]],pairs[:,0],pairs[:,1])
    assert np.array_equal(np.bincount(g[idx],minlength=K),np.bincount(g[original],minlength=K))
    assert [p[2] for p in strata(pairs,g,order)]==[p[2] for p in strata(pairs,g,original)]


def test_small():
    rng=np.random.default_rng(2002)
    x=rng.normal(size=(16,4))
    y=rng.normal(size=(6,4))
    k=ker(x,x,4);cy=ker(x,y,4).mean(1);yy=self_u(ker(y,y,4))
    pairs=np.arange(16).reshape(8,2)
    g=np.array([0,1, 1,0, 0,1, 0,0, 1,1, 1,2, 2,1, 0,2])
    chosen=pairs[:,0]
    exact=analytic(k,cy,yy,pairs,g,chosen)
    options=[]
    for a,b,w in strata(pairs,g,chosen):
        idx=range(len(a))
        combos=(product([0,1],repeat=len(a)) if w is None else
            ([int(i in s) for i in idx] for s in combinations(idx,w)))
        options.append([np.where(row,a,b) for row in combos])
    ds=[]
    sw=[]
    for item in product(*options):
        sample=np.concatenate(item)
        assert_valid(sample,pairs,g,chosen)
        ds.append(evaluate_set(k,cy,yy,sample))
        sw.append(len(np.setdiff1d(sample,chosen)))
    np.testing.assert_allclose([exact['mmd_u'],exact['expected_switches']],[np.mean(ds),np.mean(sw)],atol=1e-13,rtol=0)
    return dict(n_cases=len(ds),computed=exact,enumerated=np.mean(ds),switches=np.mean(sw))


def sim(k,cy,yy,pairs,g,chosen,exact):
    parts=list(strata(pairs,g,chosen))
    rng=np.random.default_rng(26122301)
    vals=[];sw=[]
    for _ in range(128):
        sample=draw(rng,parts)
        assert_valid(sample,pairs,g,chosen)
        vals.append(evaluate_set(k,cy,yy,sample))
        sw.append(len(np.setdiff1d(sample,chosen)))
    se=np.std(vals,ddof=1)/np.sqrt(len(vals))
    assert abs(np.mean(vals)-exact['mmd_u'])<5*se
    return dict(seed=26122301,n_draws=len(vals),sim_mean=np.mean(vals),mc_se=se,analytic=exact['mmd_u'],
        mean_switches=np.mean(sw),expected_switches=exact['expected_switches'])


def main(args):
    out=args.out
    dest=out/'pair_check.json'
    if dest.exists():raise FileExistsError(dest)
    f,r=cache_verify(out)
    assert digest(args.target)==r['target_hash'] and digest(args.panel)==f['inputs'][args.panel.name]
    small=test_small()
    d=np.load(out/'design.npz')
    y=load_stage(args.target,args.panel)[0]
    settings=read(out/'coarse_freeze.json')['cases']
    prior=read(out/'coarse.json')['cases']
    variants=read(out/'sensitivity_freeze.json')['cases']
    cases=[]
    for m,row in zip(settings,prior):
        key=m['key']
        assert key==row['key']
        path=out/'private'/'coarse'/(key+'.npz')
        assert digest(path)==m['sha']
        g=np.load(path)['g9']
        fit=np.load(model_path(out,key))
        order=perm(y.shape[0],10,m['offset'])[NTRAIN:]
        if key=='main':
            x=fit['z9'][d['idx9'][NTRAIN:]]
            target=project(y,fit['pca'],fit['center'])[order]
            high=d['later']
        else:
            assert digest(model_path(out,key))==next(v['file_sha'] for v in variants if v['key']==key)
            x=fit['z9'][NTRAIN:]
            target=project(y,fit['v'],fit['ctr'])[order]
            high=fit['high']
        bw=m['band']
        k=ker(x,x,bw)
        cy=np.zeros(len(x));yy=0.
        for block in target[:6000].reshape(3,2000,20):
            cy+=ker(x,block,bw).mean(1)/3
            yy+=self_u(ker(block,block,bw))/3
        entries=[]
        for i,(pairs,chosen,seed) in enumerate(zip(d['pairs'],high,POOLS)):
            stats=analytic(k,cy,yy,pairs,g,chosen)
            if key=='main' and i==0:mc=sim(k,cy,yy,pairs,g,chosen,stats)
            coin,shuffle,clock=row['matched_clock']['triples'][i]
            np.testing.assert_allclose(evaluate_set(k,cy,yy,chosen),clock,atol=1e-11)
            entries.append(dict(seed=seed,coin=coin,counts_only=shuffle,clock=clock,**stats))
        avg={k:np.mean([x[k] for x in entries]) for k in ('coin','counts_only','clock','mmd_u',
              'expected_switches','possible_pairs','variance_correction')}
        share=(avg['coin']-avg['mmd_u'])/(avg['coin']-avg['clock'])
        cases.append(dict(key=key,records=entries,means=avg,retained=share))
        print(key,'retained',round(share,5),'switches',round(avg['expected_switches'],2),
              'possible',round(avg['possible_pairs'],2),flush=True)
    save(dest,dict(code={s:digest(HERE/s) for s in ['pair_plan.md','pair_check.py']},
        coarse_sha=digest(out/'coarse.json'),enumerated=small,sim=mc,cases=cases,all_majority=all(v['retained']>=.5 for v in cases)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('out','target','panel'):p.add_argument('--'+flag,type=Path,required=True)
    with threadpool_limits(limits=2):main(p.parse_args())
