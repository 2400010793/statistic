"""Evaluate the frozen early ranking, predicted samples, and label-using diagnostic."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from research import (HERE,K,P,POOLS,NTRAIN,STAGES,split,project,qc,save,digest,read,load_stage,
                      classifier,score,bracket,auc,mean_x,ker,self_u)


def table_auc(a,b,u,v):
    n1=np.bincount(u,minlength=K)
    n2=np.bincount(v,minlength=K)
    assert n1.min()>0 and n2.min()>0
    cell=np.empty((K,K))
    for i in range(K):
        group=np.sort(a[u==i])
        for j in range(K):
            z=b[v==j]
            cell[i,j]=np.mean(np.searchsorted(group,z,'left')+
                              np.searchsorted(group,z,'right'))/(2*len(group))
    rate1=n1/len(u)
    rate2=n2/len(v)
    total=auc(a,b)
    np.testing.assert_allclose(rate1@cell@rate2,total,atol=1e-12)
    return dict(auc=total,origin_n=n1,target_n=n2,all_pairs=cell,
                same_group=np.diag(cell),same_origin_weighted=rate1@np.diag(cell),
                same_equal=np.diag(cell).mean(),same_target_weighted=rate2@np.diag(cell),
                marginal_at_origin_mix=rate1@cell@rate1,
                marginal_at_target_mix=rate2@cell@rate2)


def pair_geometry(d0,cross,norm):
    # KME(P+s*d)-KME(Q) = s*d - g
    assert norm>1e-16 and d0>1e-16
    s=cross/norm
    bounded=float(np.clip(s,0,1))
    return dict(random=d0,dot=cross,squared_shift=norm,angle_cosine=cross/np.sqrt(norm*d0),
        later=d0-2*cross+norm,earlier=d0+2*cross+norm,
        optimum=s,bounded_optimum=bounded,min_over_forward=d0-2*cross*bounded+norm*bounded**2,
        forward_relative_drop=(2*cross-norm)/d0)


def two_sample_aucs(sa,sb,sc,g8,g9,g10):
    return dict(early=table_auc(sa,sb,g8,g9),transfer=table_auc(sb,sc,g9,g10),
        score_quantiles={stage:np.percentile(q,[5,25,50,75,95]) for stage,q in zip(STAGES,(sa,sb,sc))})


def expected_metrics(hat,z9,x9,x10mean,kxx,kxy_mean,yy,g9,g10,weights):
    w0=weights[0]
    d=weights[1]-w0
    assert np.allclose(d,w0-weights[2])
    prod=kxx@w0
    d0=w0@prod-2*w0@kxy_mean+yy
    geometry=pair_geometry(d0,d@(kxy_mean-prod),d@kxx@d)
    direct_mmd=np.array([w@kxx@w-2*w@kxy_mean+yy for w in weights])
    np.testing.assert_allclose(direct_mmd,[geometry[n] for n in ('random','later','earlier')],atol=1e-13)
    gene=x9.T@weights.T
    dx=gene[:,1]-gene[:,0]
    dg=x10mean-gene[:,0]
    gened=pair_geometry(dg@dg/P,(dg@dx)/P,(dx@dx)/P)
    np.testing.assert_allclose(np.mean((gene-x10mean[:,None])**2,axis=0),
                               [gened[n] for n in ('random','later','earlier')],atol=1e-12)
    tg=np.bincount(g10,minlength=K)/len(g10)
    out={}
    for arm,w in zip(('random','later','earlier'),weights):
        group=np.bincount(g9,weights=w,minlength=K)
        xc=z9-w@z9
        cv=(xc*w[:,None]).T@xc
        out[arm]=dict(group=group,tv=abs(group-tg).sum()/2,
            population_covariance_rel=np.linalg.norm(cv-hat)/np.linalg.norm(hat),
            mmd_v=geometry[arm],rmse=np.sqrt(gened[arm]),ess=1/(w@w))
    return dict(kernel=geometry,genes=gened,all_rows=out)


def avg_normed(a,b):
    values=1-np.array(a)/np.array(b)
    return dict(mean=values.mean(),wins=int(np.sum(values>0)),range=[min(values),max(values)],paired=values)


def main(args):
    out=args.out
    if (out/'results.json').exists():raise FileExistsError('Use fresh output')
    f=read(out/'freeze.json')
    for fn,h in f['code'].items():assert digest(HERE/fn)==h,fn
    for fn,h in f['frozen'].items():assert digest(out/fn)==h,fn
    assert digest(args.panel)==f['inputs'][args.panel.name]
    assert digest(args.source)==f['inputs'][args.source.name]
    d=np.load(out/'design.npz',allow_pickle=False)
    fit=np.load(out/'private/fit.npz',allow_pickle=False)
    i8,i9=d['idx8'][NTRAIN:],d['idx9'][NTRAIN:]
    x=load_stage(args.source,args.panel)[0][i9]
    # First access to the final day; nothing below is used to choose prediction rows.
    target_hash=digest(args.target)
    y,ann=load_stage(args.target,args.panel)
    q10,profile=qc(y)
    v,ctr=fit['pca'],fit['center']
    z10=project(y,v,ctr)
    gg=cdist(z10,fit['centroids'],'sqeuclidean').argmin(axis=1)
    order=split(y.shape[0],10)
    train,te=order[:NTRAIN],order[NTRAIN:]
    assert te.size==12979 and not np.intersect1d(te,train).size
    g8=fit['g8'][i8];g9=fit['g9'][i9];g10=gg[te]
    train9=d['idx9'][:NTRAIN]
    z9=fit['z9'][i9]
    np.testing.assert_allclose(z9,project(x,v,ctr),atol=1e-10)
    zt=z10[te]
    np.savez_compressed(out/'eval_design.npz',idx10=order,g8=g8,g9=g9,g10=g10)
    models=dict(gene=(fit['z9'],z10,fit['coef'],fit['s8'],fit['s9']),
                profile=(fit['q9'],q10,fit['qcoef'],fit['c8'],fit['c9']))
    all_auc={}
    to_store={}
    for name,(u9,u10,early,s8,s9) in models.items():
        late=score(u10[te],early)
        np.testing.assert_allclose(s9,score(u9[i9],early))
        result=two_sample_aucs(s8,s9,late,g8,g9,g10)
        np.testing.assert_allclose(result['early']['auc'],f['early_auc'][name])
        beta=classifier(u9[train9],u10[train])
        pos9,pos10=score(u9[i9],beta),score(u10[te],beta)
        result['refit_target_diagnostic']=table_auc(pos9,pos10,g9,g10)
        all_auc[name]=result
        to_store['early_'+name+'10']=late
        to_store['refit_'+name+'9']=pos9
        to_store['refit_'+name+'10']=pos10
        print(name,'early / transfer / refit',
            *(round(result[k]['auc'],6) for k in ('early','transfer','refit_target_diagnostic')),flush=True)
    np.savez(out/'private/eval.npz',z10=z10,g10=gg,q10=q10,a10=ann,**to_store)
    y=y[te]
    mu=mean_x(y)
    cov=np.cov(zt.T,ddof=1)
    tg=np.bincount(g10,minlength=K)/len(g10)
    bw=f['bandwidth_sq']
    kxx=ker(z9,z9,bw)
    cy=np.empty((3,len(z9)))
    yy_batches=[]
    for j,batch in enumerate(zt[:6000].reshape(3,2000,20)):
        cy[j]=ker(z9,batch,bw).mean(axis=1)
        yy_batches.append(self_u(ker(batch,batch,bw)))
    q9=fit['q9'][i9]
    records=[]
    for name in f['arms']:
        for seed,idx in zip(POOLS,d[name]):
            ss=z9[idx]
            assert np.unique(idx).size==2000
            pred=mean_x(x[idx])
            tv=np.bincount(g9[idx],minlength=K)/len(idx)
            mmd=self_u(kxx[np.ix_(idx,idx)])+np.array(yy_batches)-2*cy[:,idx].mean(axis=1)
            records.append(dict(arm=name,seed=seed,mmd2=mmd.mean(),batch_mmd2=mmd,rmse=np.sqrt(np.mean((pred-mu)**2)),
                    cov_rel=np.linalg.norm(np.cov(ss.T,ddof=1)-cov)/np.linalg.norm(cov),
                    tv=abs(tv-tg).sum()/2,group=tv,median_detected=np.median(q9[idx,0]),
                    mean_clock=fit['s9'][idx].mean(),mean_detected=q9[idx,0].mean()))
    means={};comparisons={}
    keys=['mmd2','rmse','cov_rel','tv','median_detected','mean_clock','mean_detected']
    def values(label,key):return [res[key] for res in records if res['arm']==label]
    for arm in f['arms']:
        means[arm]={key:np.mean(values(arm,key)) for key in keys}
        means[arm]['group']=np.mean(values(arm,'group'),axis=0)
        if arm!='random':
            comparisons[arm]={key:avg_normed(values(arm,key),values('random',key)) for key in keys[:4]}
    print('Empirical outputs scored.',means['later']['mmd2'],means['random']['mmd2'],flush=True)
    mean_k=np.zeros(len(z9))
    yy=0.
    for i in range(0,len(zt),384):
        block=zt[i:i+384]
        mean_k+=ker(z9,block,bw).sum(1)/len(zt)
        yy+=ker(zt,block,bw).sum()/len(zt)**2
    geom=expected_metrics(np.cov(zt.T,ddof=0),z9,x,mu,kxx,mean_k,yy,g9,g10,fit['w'])
    test=all_auc['gene']
    drop=test['early']['auc']>=.95 and test['transfer']['auc']<.75
    primary=comparisons['later']['mmd2']
    gate=primary['mean']>=.01 and primary['wins']>=10 and means['later']['mmd2']<means['earlier']['mmd2']
    decision=dict(large_ranking_drop=drop,distinct_if_refit=test['refit_target_diagnostic']['auc']>=.9,
                  predictive_gate=gate,costs_above_one_pct=[k for k in keys[1:4] if comparisons['later'][k]['mean']<-.01])
    report=dict(freeze_sha=digest(out/'freeze.json'),target_hash=target_hash,eval_code=digest(Path(__file__)),
            eval_design=digest(out/'eval_design.npz'),profiles=profile,auc=all_auc,means=means,comparisons=comparisons,
            test_target=dict(n=len(zt),group=tg,median_detected=np.median(q10[te,0]),logit_mean=to_store['early_gene10'].mean()),
            population=geom,decision=decision,records=records)
    assert target_hash==digest(args.target)
    save(out/'results.json',report)
    print('Decision',decision,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','panel','target','out'):p.add_argument('--'+name,type=Path,required=True)
    with threadpool_limits(limits=2):
        main(p.parse_args())
