"""Post-hoc checks. Hold predicted cells fixed when changing the evaluation partition."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from core import (HERE, K, SEED, SEEDS, ARMS, P, read_stage, norm, group_means,
                  count_groups, quotas, sha, save, transform, csr_digest)


def flexible_means(x,g,k):
    counts=np.bincount(g,minlength=k)
    if counts.min()==0:
        return None
    return np.stack([np.asarray(x[g==i].sum(axis=0,dtype='f8')).ravel()/n
                     for i,n in enumerate(counts)])


def projections(x,v,offset):
    return np.vstack([norm(x[i:i+256])@v-offset for i in range(0,x.shape[0],256)])


def partition_check(x9, y, pool, fits, z10, original, groups10):
    checks=[]
    for k,seed,km,g9 in fits:
        g10=km.predict(z10)
        if (k,seed)==(K,SEED):
            np.testing.assert_array_equal(g10,groups10)
        w=np.bincount(g10,minlength=k)/len(g10)
        c=flexible_means(y,g10,k)
        row=dict(k=k,seed=seed,target_counts=np.bincount(g10,minlength=k).tolist(),
                 min_source_per_pool=[int(np.bincount(g9[ix],minlength=k).min()) for ix in pool])
        if c is None or min(row['min_source_per_pool'])==0:
            row['status']='empty evaluation group'
            checks.append(row)
            continue
        groups_by_arm={}
        for arm, x in x9.items():
            scores=[]
            for ix in list(pool)+[np.arange(len(g9))]:
                mu=flexible_means(x[ix],g9[ix],k)
                sq=np.mean((mu-c)**2,axis=1)
                scores.append([float(np.sqrt(w@sq)),float(np.sqrt(sq.mean()))])
            groups_by_arm[arm]=np.array(scores)
        rel=1-groups_by_arm['forward']/groups_by_arm['copy']
        row.update(status='ok',mean_gain=rel[:-1].mean(0).tolist(),
                   wins=(rel[:-1]>0).sum(0).tolist(),full_gain=rel[-1].tolist(),
                   by_arm={key:v.tolist() for key,v in groups_by_arm.items()})
        if (k,seed)==(K,SEED):
            for arm,values in groups_by_arm.items():
                ref=[[r['within'],r['equal']] for r in original['records'] if r['arm']==arm]
                np.testing.assert_allclose(values[:-1],ref,atol=1e-12,rtol=0)
        checks.append(row)
        print('Partition',k,seed,'gain',row['mean_gain'],flush=True)
    return checks


def direct_moments(x,groups,earlier,base,coeffs):
    # Independent dense decoder: no sparse transformations and no trace shortcut.
    means=[]
    variances=[]
    for k in range(K):
        members=np.flatnonzero(groups==k)
        total=np.zeros(P)
        m2=np.zeros(P)
        seen=0
        good=base[k]>0
        gain=np.ones(P)
        gain[good]=np.clip(1+coeffs[k]*(1-earlier[k,good]/base[k,good]),.8,1.2)
        for i in range(0,len(members),160):
            d=x[members[i:i+160]].toarray().astype('f8')
            if coeffs[k]!=0:
                d=np.expm1(d*gain)
                d=np.log1p(d*(10000/d.sum(1,keepdims=True))).astype('f4').astype('f8')
            count=len(d)
            chunk_mean=d.mean(0)
            diff=chunk_mean-total
            m2+=((d-chunk_mean)**2).sum(0)+diff**2*(seen*count/(seen+count))
            total+=diff*(count/(seen+count))
            seen+=count
        means.append(total)
        variances.append((m2/(seen-1)).mean())
    return np.stack(means),np.asarray(variances)


def decompose(mu,var,goal,w,counts):
    residual=float(w@np.mean((mu-goal)**2,axis=1))
    sampling=float(w@((1/quotas(counts,2000)-1/counts)*var))
    return dict(residual=residual,sampling=sampling,total=residual+sampling)


def difference(base,model):
    a={n:base[n]-model[n] for n in base}
    a['sampling_share_of_gain']=a['sampling']/a['total'] if a['total'] else None
    return a


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--ablation',type=Path,required=True)
    args=p.parse_args()
    out=args.out
    if (out/'sensitivity.json').exists():
        p.error('Results exist. Use a new run.')
    fit=json.loads((out/'fit.json').read_text())
    main_result=json.loads((out/'results.json').read_text())
    model=np.load(out/'private/model.npz',allow_pickle=False)
    ix=np.load(out/'sampling.npz',allow_pickle=False)
    pool=ix['sources']
    g9=model['groups']
    a,b=model['early'],model['middle']
    v=model['components'].T
    offset=model['pca_mean'].reshape(1,-1)@v
    x8=read_stage(args.data/'raw/T1/E8.5_RNA.h5ad',args.panel)[0]
    x9=read_stage(args.data/'raw/T1/E9.5_RNA.h5ad',args.panel)[0]
    tr=np.vstack([norm(x8[ix['training8']]),norm(x9[ix['training9']])])@v-offset
    del x8
    z9=projections(x9,v,offset)
    y9,_=transform(x9,g9,a,b,.25)
    assert csr_digest(y9)==fit['arm_digests']['forward'] and csr_digest(x9)==fit['arm_digests']['copy']
    fits=[]
    for k in (8,12,16):
        for seed in (SEED,2026121501,2026121502):
            km=KMeans(k,n_init=10,random_state=seed).fit(tr)
            labels=km.predict(z9)
            if (k,seed)==(K,SEED):
                np.testing.assert_array_equal(labels,g9)
            fits.append((k,seed,km,labels))
    save(out/'partitions_frozen.json',dict(inputs=fit['input_hashes'],code_sha=sha(Path(__file__)),
        plan_sha=sha(HERE/'sensitivity_plan.md'),centers={f'{k}_{s}':km.cluster_centers_.tolist() for k,s,km,_ in fits}))
    target=args.data/'p3/T1/E10.5_RNA.h5ad'
    assert sha(target)==main_result['target']['sha256']
    y=read_stage(target,args.panel)[0]
    z10=projections(y,v,offset)
    g10=np.load(out/'evaluation.npz')['target_group']
    checks=partition_check({'copy':x9,'forward':y9},y,pool,fits,z10,main_result,g10)
    del y9
    old=np.load(args.ablation/'frozen_design.npz',allow_pickle=False)
    for name,arr in [('sources',pool[:3]),('early_means',a),('middle_means',b),
                     ('pca_components',v.T),('e10_groups',g10)]:
        np.testing.assert_array_equal(old[name],arr)
    n=count_groups(g9)
    w=count_groups(g10)/len(g10)
    goal=group_means(y,g10)
    errors={}
    moments={}
    risks={}
    for arm,s in ARMS.items():
        mu,var=direct_moments(x9,g9,a,b,np.full(K,s))
        ref=np.load(out/'private'/f'{arm}.npz')
        np.testing.assert_allclose(mu,ref['full'],atol=2e-10,rtol=1e-9)
        np.testing.assert_allclose(var,ref['variance'],atol=2e-12,rtol=1e-10)
        errors[arm]=dict(mean_abs_max=float(abs(mu-ref['full']).max()),
                         variance_abs_max=float(abs(var-ref['variance']).max()))
        moments[arm]=(mu,var)
        risks[arm]=decompose(mu,var,goal,w,n)
        print('Direct check',arm,errors[arm],flush=True)
    cal=[]
    for fold in (0,1):
        rows=old[f'e10_fold{1-fold}']
        target_mu=group_means(y[rows],g10[rows])
        weights=count_groups(g10[rows])/len(rows)
        rr={}
        for arm in ('copylast','global_cross','group_naive','group_cross'):
            steps=old[f'fold{fold}_{arm}_coefficients']
            mu,var=moments['copy'] if arm=='copylast' else direct_moments(x9,g9,a,b,steps)
            rr[arm]=decompose(mu,var,target_mu,weights,n)
        cal.append(dict(fold=fold,risks=rr,delta={base:difference(rr[base],rr['group_cross'])
                   for base in ('copylast','global_cross','group_naive')}))
        print('Calibrated diagnostic checked',fold,flush=True)
    save(out/'sensitivity.json',dict(scope='Post-hoc sensitivity; evaluation variants are not independent targets.',
        frozen_plan=sha(HERE/'sensitivity_plan.md'),frozen_partition_hash=sha(out/'partitions_frozen.json'),
        evaluation_order=['target_weighted','equal'],row_order=SEEDS+['all'],
        main_results=sha(out/'results.json'),archived_design=sha(args.ablation/'frozen_design.npz'),
        direct_dense_max_errors=errors,base_risks=risks,mean_gain_decomposition=difference(risks['copy'],risks['forward']),
        partitions=checks,calibrated_diagnostic=cal))


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
