"""Exploratory stress tests and a matched-budget, probabilistic selection experiment."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from research import (HERE, NTRAIN, SEED, POOLS, K, read, save, digest, project, load_stage,
                      bracket, select, ker, auc)
from mechanism import cache_verify, aggregates, cov_w
from coarse import SCRAMBLE, model_path
from sensitivity import u_arms, perm

CHANGE_SEED=20000
MATCH_SEED=30000


def budget(pairs,s):
    left,right=pairs.transpose(2,0,1)
    gap=s[right]-s[left]
    a=np.tanh(np.maximum(gap,0)*.5)
    soft=left.copy()
    matched=left.copy()
    n=[]
    eligible=[]
    for i,seed in enumerate(POOLS):
        avail=np.flatnonzero(gap[i]>0)
        idx=np.flatnonzero(np.random.default_rng(seed+CHANGE_SEED).random(len(a[i]))<a[i])
        draw=np.random.default_rng(seed+MATCH_SEED).random(len(a[i]))
        ctl=avail[np.argsort(draw[avail])[:len(idx)]]
        soft[i,idx]=right[i,idx]
        matched[i,ctl]=right[i,ctl]
        n.append(len(idx))
        eligible.append(len(avail))
    assert np.array_equal((soft!=left).sum(1),(matched!=left).sum(1))
    return soft,matched,n,eligible


def clustered(z8,z9,n,seed):
    train=np.r_[z8[:1500],z9[:1500]]
    km=KMeans(n,n_init=10,random_state=seed).fit(train)
    u=km.predict(z8[:NTRAIN])
    v=km.predict(z9)
    g=v[NTRAIN:]
    trend=np.log((np.bincount(v[:NTRAIN],minlength=n)+.5)/(np.bincount(u,minlength=n)+.5))
    return trend[g]


def early(args):
    out=args.out
    loc=out/'private'/'stress'
    loc.mkdir(parents=True,exist_ok=False)
    f=read(out/'freeze.json')
    cq=read(out/'coarse_freeze.json')
    sf=read(out/'sensitivity_freeze.json')
    assert digest(args.stage8)==f['inputs'][args.stage8.name] and digest(args.panel)==f['inputs'][args.panel.name]
    assert digest(out/'design.npz')==f['frozen']['design.npz']
    d=np.load(out/'design.npz')
    assert digest(model_path(out,'main'))==f['frozen']['private/fit.npz']
    a=np.load(model_path(out,'main'))
    z8=a['z8'][d['idx8']]
    z9=a['z9'][d['idx9']]
    selections={}
    for n in (8,12,16):
        for seed in range(SEED,SEED+3):
            name='k%d_%d'%(n,seed)
            s=clustered(z8,z9,n,seed)
            selections[name]=select(d['pairs'],s)[0]
    x8=load_stage(args.stage8,args.panel)[0]
    for m in sf['cases']:
        if m['mode']!='genes':continue
        key=m['key']
        assert digest(model_path(out,key))==m['file_sha']
        w=np.load(model_path(out,key))
        u=project(x8,w['v'],w['ctr'])[d['idx8']]
        selections[key]=select(d['pairs'],clustered(u,w['z9'],K,SEED))[0]
    budgets=[]
    for case in cq['cases']:
        key=case['key']
        file=out/'private'/'coarse'/(key+'.npz')
        assert digest(file)==case['sha']
        source=np.load(file)
        if key=='main':
            assert np.array_equal(source['high'],selections['k12_'+str(SEED)])
        soft,ctl,n,available=budget(d['pairs'],source['score'])
        selections['soft_'+key]=soft
        selections['matched_'+key]=ctl
        budgets.append(dict(key=key,n_changed=n,eligible=available))
    train=np.r_[a['g8'][d['idx8'][:NTRAIN]],a['g9'][d['idx9'][:NTRAIN]]]
    sc=cq['cases'][0]
    raw=np.asarray(sc['direction'])
    fake=[]
    shuffled=[]
    for seed in SCRAMBLE:
        pseudo=np.random.default_rng(seed).permutation(train)
        f1=np.bincount(pseudo[:NTRAIN],minlength=K)
        f2=np.bincount(pseudo[NTRAIN:],minlength=K)
        fake.append(np.log((f2+.5)/(f1+.5)))
        shuffled.append(np.random.default_rng(seed+40000).permutation(raw))
    for name,arr in selections.items():
        assert arr.shape==(len(POOLS),2000)
        assert ((arr==d['random'])|(arr==d['random_b'])).all()
    np.savez_compressed(loc/'selected.npz',**selections,shuffled_labels=fake,shuffled_groups=shuffled)
    save(out/'stress_freeze.json',dict(code={s:digest(HERE/s) for s in ('stress_plan.md','stress.py',
        'coarse.py','sensitivity.py','research.py','mechanism.py')},budgets=budgets,
        sources={s:digest(out/s) for s in ('freeze.json','coarse_freeze.json','sensitivity_freeze.json')},
        variants=list(selections),selection_sha=digest(loc/'selected.npz')))
    print('Frozen extra samples',len(selections),[round(np.mean(i['n_changed'])) for i in budgets],flush=True)


def null_test(z9,zt,g9,kk,cy,yy,dirs,true):
    # Under ties the marginal selection law averages over random left/right orientation.
    group_support=np.eye(K)[g9]
    counts=group_support.sum(0)
    def rank_to_weight(v):
        above=(v[:,None]>v[None,:])@counts
        ties=(v[:,None]==v[None,:])@counts-1
        return 2*(above+ties*.5)/(len(g9)*(len(g9)-1))
    all_dir=np.vstack([true,dirs])
    wt=np.stack([rank_to_weight(u) for u in all_dir])
    np.testing.assert_allclose(wt@counts,1,atol=1e-11)
    np.testing.assert_allclose(wt[0][g9],bracket(true[g9])[1])
    blocks=group_support.T@kk@group_support
    ag=group_support.T@cy
    ms=np.sum((wt@blocks)*wt,axis=1)-2*wt@ag+yy
    cv=np.cov(zt.T,ddof=0)
    cov=np.array([np.linalg.norm(cov_w(z9,x[g9])-cv)/np.linalg.norm(cv) for x in wt])
    return dict(original_mmd_v=ms[0],original_cov_rel=cov[0],n=len(ms)-1,
        at_least_mmd=int((ms[1:]<=ms[0]+1e-12).sum()),
        at_least_both=int(((ms[1:]<=ms[0]+1e-12)&(cov[1:]<=cov[0]+1e-12)).sum()),
        mmd_v=ms[1:],cov_rel=cov[1:])


def ceiling(g,gt,pairs,arms):
    n=len(g)
    m=int((g==0).sum())
    target=(gt==0).mean()
    potential=(g[pairs]==0).any(axis=2).sum(1)
    actual={name:(g[idx]==0).sum(axis=1) for name,idx in arms.items()}
    assert all(np.all(x<=potential) for x in actual.values())
    max_freq=1-(n-m)*(n-m-1)/(n*(n-1))
    assert target>max_freq and target>m/2000
    return dict(source_n=n,source_cluster_n=m,target_n=len(gt),target_cluster_n=int((gt==0).sum()),
        target_frequency=target,any_unique_upper=m/2000,any_unique_min_tv=target-m/2000,
        expected_pair_upper=max_freq,expected_pair_min_tv=target-max_freq,
        real_pool_upper=potential,real_pool_min_tv=target-potential/2000,
        actual_counts=actual,unused_on_average={k:(potential-x).mean() for k,x in actual.items()})


def evaluate(args):
    out=args.out
    dest=out/'stress.json'
    if dest.exists():raise FileExistsError(dest)
    f,r=cache_verify(out)
    plan=read(out/'stress_freeze.json')
    for fn,h in plan['code'].items():assert digest(HERE/fn)==h
    for fn,h in plan['sources'].items():assert digest(out/fn)==h
    inp=out/'private'/'stress'/'selected.npz'
    assert digest(inp)==plan['selection_sha']
    assert digest(args.target)==r['target_hash'] and digest(args.panel)==f['inputs'][args.panel.name]
    blocks=read(out/'sensitivity_freeze.json')['cases']
    coarse=read(out/'coarse_freeze.json')['cases']
    d=np.load(out/'design.npz')
    a=np.load(model_path(out,'main'))
    z9=a['z9'][d['idx9'][NTRAIN:]]
    e=np.load(out/'eval_design.npz')
    g,gt=e['g9'],e['g10']
    y=load_stage(args.target,args.panel)[0]
    zt=project(y,a['pca'],a['center'])[e['idx10'][NTRAIN:]]
    test=np.load(inp)
    kk,_,_,cy,yy=aggregates(z9,zt,f['bandwidth_sq'])
    nulls={s:null_test(z9,zt,g,kk,cy,yy,test[s],np.asarray(coarse[0]['direction']))
           for s in ('shuffled_groups','shuffled_labels')}
    del kk
    print('Chance reference',[n['at_least_mmd'] for n in nulls.values()],flush=True)
    for q in nulls.values():
        np.testing.assert_allclose(q['original_mmd_v'],read(out/'coarse.json')['coarse_all']['mmd_v'],atol=1e-11)
    slots=dict(random=d['random'],clock=d['later'],coarse=test['k12_'+str(SEED)],
               soft=test['soft_main'],matched=test['matched_main'])
    bound=ceiling(g,gt,d['pairs'],slots)
    km_arms={key:test[key] for key in plan['variants'] if key.startswith('k')}
    partition=u_arms(z9,zt,f['bandwidth_sq'],dict(random=d['random'],clock=d['later'],**km_arms))
    print('Partition gains',[(k,round(v['relative_drop'],3)) for k,v in partition.items()],flush=True)
    crosses={}
    for m in blocks:
        if m['mode']!='genes':continue
        key=m['key']
        other=next(u for u in blocks if u['mode']=='genes' and u['seed']==m['seed'] and u['fold']!=m['fold'])
        for model in (m,other):
            assert digest(model_path(out,model['key']))==model['file_sha']
        basis=np.load(model_path(out,other['key']))
        clock=np.load(model_path(out,key))['high']
        t=project(y,basis['v'],basis['ctr'])[e['idx10'][NTRAIN:]]
        choices=dict(random=d['random'],clock=clock,coarse=test[key])
        crosses[key]=u_arms(basis['z9'][NTRAIN:],t,other['bw'],choices)
        print('Disjoint',key,'gains',*[round(v['relative_drop'],4) for v in crosses[key].values()],flush=True)
    outcomes=[]
    for m in coarse:
        key=m['key']
        if key=='main':
            x,u=z9,zt
        else:
            basis=np.load(model_path(out,key))
            assert digest(model_path(out,key))==next(c['file_sha'] for c in blocks if c['key']==key)
            x=basis['z9'][NTRAIN:]
            u=project(y,basis['v'],basis['ctr'])[perm(y.shape[0],10,m['offset'])[NTRAIN:]]
        file=out/'private'/'coarse'/(key+'.npz')
        assert digest(file)==m['sha']
        choices=dict(random=d['random'],coarse=np.load(file)['high'],soft=test['soft_'+key],
                     matched=test['matched_'+key])
        arms=u_arms(x,u,m['band'],choices)
        win=all(arms['soft'][q]<arms['matched'][q] for q in ('mmd2','cov_rel'))
        outcomes.append(dict(key=key,arms=arms,soft_beats_both=win))
        print('Soft vs equal swaps',key,win,round(arms['soft']['relative_drop'],4),
            round(arms['matched']['relative_drop'],4),flush=True)
    wins=sum(i['soft_beats_both'] for i in outcomes)
    save(dest,dict(primary_sha=digest(out/'results.json'),freeze_sha=digest(out/'stress_freeze.json'),
        nulls=nulls,coverage=bound,partitions=partition,disjoint=crosses,budget=outcomes,budget_wins=wins,
        budget_gate=wins>=4))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='phase',required=True)
    for cmd,name in [('fit','stage8'),('evaluate','target')]:
        p=sub.add_parser(cmd)
        for key in ['out','panel',name]:p.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        (early if args.phase=='fit' else evaluate)(args)
