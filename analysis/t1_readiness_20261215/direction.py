"""Follow-up diagnostic. Fix edit sizes within each original cluster before comparing directions."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from core import (HERE, K, P, SEED, SEEDS, sha, save, read_stage, count_groups, group_means,
                  transform, csr_digest)
from sensitivity import flexible_means, projections
from evaluate import kernel, off_diagonal

NAMES = ('group', 'shared', 'pooled')
PLANS = ('direction_plan.md', 'direction.py', 'core.py', 'evaluate.py', 'sensitivity.py')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def edit_summary(x, z, g):
    assert z.shape==x.shape and z.nnz==x.nnz and z.data.min()>0
    delta=z.data.astype('f8')-x.data
    sq=np.add.reduceat(delta*delta, x.indptr[:-1])/P
    return np.sqrt(np.bincount(g,weights=sq)/count_groups(g)), sq


def data_positions(x, g, k):
    # Concatenate all CSR spans from one group without building a dense cell x gene array.
    return np.concatenate([np.arange(x.indptr[i],x.indptr[i+1],dtype=np.int32)
                           for i in np.flatnonzero(g==k)])


def balance(x, z, g, rms, goals, stored=None):
    y=z.copy()
    mix=[]
    for k in range(K):
        if rms[k]==goals[k]:
            mix.append(1.)
            continue
        ix=data_positions(x,g,k)
        nx=P*np.count_nonzero(g==k)
        orig=x.data[ix].astype('f8')
        u=np.expm1(orig)
        change=np.expm1(z.data[ix].astype('f8'))-u
        if stored is None:
            lo,hi=0.,1.
            for _ in range(23):
                v=(lo+hi)/2
                diff=np.log1p(u+v*change)-orig
                if np.sum(diff*diff)<nx*goals[k]**2:
                    lo=v
                else:
                    hi=v
            v=(lo+hi)/2
        else:
            v=stored[k]
        y.data[ix]=np.log1p(u+v*change).astype('f4')
        mix.append(float(v))
    totals=np.add.reduceat(np.expm1(y.data.astype('f8')),y.indptr[:-1])
    np.testing.assert_allclose(totals,10000,rtol=1e-5)
    return y,mix


def prepare(out, early, panel, rerun=None):
    fit=read(out/'fit.json')
    for rel in ('private/model.npz','sampling.npz'):
        assert sha(out/rel)==fit['frozen_hashes'][rel]
    fn=early/'E9.5_RNA.h5ad'
    assert sha(fn)==fit['input_hashes'][fn.name] and sha(panel)==fit['input_hashes'][panel.name]
    model=np.load(out/'private/model.npz',allow_pickle=False)
    a,b,g=model['early'],model['middle'],model['groups']
    x=read_stage(fn,panel)[0]
    assert csr_digest(x)==fit['arm_digests']['copy']
    n8,n9=[np.asarray(fit['counts'][name]) for name in ('E8.5','E9.5')]
    np.testing.assert_array_equal(count_groups(g),n9)
    w8,w9=n8/n8.sum(),n9/n9.sum()
    d={'shared':w9@(b-a), 'pooled':w9@b-w8@a}
    # transform(x,g,A,b,.25) uses b-A in its numerator. Reuse the same clipping and row decoder.
    ys={'copy':x}
    raw={}
    for name in NAMES:
        previous=a if name=='group' else b-d[name][None,:]
        z,_=transform(x,g,previous,b,.25)
        ys[name]=z
        raw[name]=edit_summary(x,z,g)[0]
    assert csr_digest(ys['group'])==fit['arm_digests']['forward']
    budget=np.minimum.reduce(list(raw.values()))
    assert budget.min()>0
    mixes={}
    for name in NAMES:
        ys['matched_'+name],mixes[name]=balance(x,ys[name],g,raw[name],budget,
            None if rerun is None else rerun['mixes'][name])
        print('Prepared',name,flush=True)
    info=dict(code={n:sha(HERE/n) for n in PLANS},fit_sha256=sha(out/'fit.json'),arms={},mixes=mixes,
              budget=budget.tolist(),seeds=SEEDS,
              description='All-cell log expression edit RMS matched separately in each E9.5 source cluster.')
    edit={}
    for name,y in ys.items():
        rms,edit[name]=edit_summary(x,y,g)
        info['arms'][name]=dict(rms=rms.tolist(),digest=csr_digest(y))
        if name.startswith('matched_'):
            np.testing.assert_allclose(rms,budget,rtol=0,atol=1e-6)
    if rerun is not None:
        assert info==rerun
    return info,ys,edit,model


def score(out,target,panel,info,ys,edit,model):
    fit=read(out/'fit.json')
    ix=np.load(out/'sampling.npz',allow_pickle=False)['sources']
    g=model['groups']
    comp=np.ascontiguousarray(model['components']).T
    offset=model['pca_mean'].reshape(1,-1)@comp
    ref=read(out/'results.json')
    assert sha(target)==ref['target']['sha256']
    y=read_stage(target,panel)[0]
    target_z=projections(y,comp,offset)
    tg=cdist(target_z,model['centers'],'sqeuclidean').argmin(axis=1)
    orig=np.load(out/'evaluation.npz',allow_pickle=False)
    np.testing.assert_array_equal(tg,orig['target_group'])
    ids=orig['mmd_subsets']
    w=count_groups(tg)/len(tg)
    c=group_means(y,tg)
    source=(count_groups(g)/len(g))@model['middle']
    goal=w@c
    actual=goal-source
    bandwidth=fit['bandwidth_squared']
    yt=y@comp-offset
    cov=np.cov(yt.T,ddof=1)
    target_u=[off_diagonal(kernel(yt[q],yt[q],bandwidth)) for q in ids]
    records=[]
    full={}
    for arm,x in ys.items():
        z=x@comp-offset
        sq=np.mean((group_means(x,g)-c)**2,axis=1)
        full[arm]=dict(within=np.sqrt(w@sq),equal=np.sqrt(sq.mean()))
        for seed,rows in zip(SEEDS,ix):
            u=group_means(x[rows],g[rows])
            loss=np.mean((u-c)**2,axis=1)
            pred=(count_groups(g[rows])/len(rows))@u
            shift=pred-source
            zz=z[rows]
            base=off_diagonal(kernel(zz,zz,bandwidth))
            mm=[base+b-2*kernel(zz,yt[q],bandwidth).mean() for q,b in zip(ids,target_u)]
            records.append(dict(seed=seed,arm=arm,within=np.sqrt(w@loss),equal=np.sqrt(loss.mean()),
                pooled=np.sqrt(np.mean((pred-goal)**2)),mmd2=np.mean(mm),
                cosine=(shift@actual)/(np.linalg.norm(shift)*np.linalg.norm(actual)),
                cov_rel=np.linalg.norm(np.cov(zz.T,ddof=1)-cov)/np.linalg.norm(cov),
                rms_edit=np.sqrt(edit[arm][rows].mean()),group_mse=loss.tolist()))
        print('Scored',arm,flush=True)
    by={(r['arm'],r['seed']):r for r in records}
    keys=('within','equal','pooled','cosine','mmd2','cov_rel','rms_edit')
    metrics={name:{k:np.mean([by[name,j][k] for j in SEEDS]) for k in keys} for name in ys}
    for row in ref['records']:
        if row['arm'] in ('forward','copy'):
            new=by['group' if row['arm']=='forward' else 'copy',row['seed']]
            for key in keys:
                np.testing.assert_allclose(row[key],new[key],atol=1e-10,rtol=1e-9)
    comparisons={}
    for a,b in [('matched_group','matched_shared'),('matched_shared','matched_group'),
                ('group','shared'),('shared','pooled')]+[(name,'copy') for name in ys if name!='copy']:
        gain=np.array([1-by[a,j]['within']/by[b,j]['within'] for j in SEEDS])
        fg=1-full[a]['within']/full[b]['within']
        comparisons[a+'_vs_'+b]=dict(mean=gain.mean(),wins=int((gain>0).sum()),
            min=gain.min(),max=gain.max(),full_gain=fg,
            passes=bool(gain.mean()>=.001 and (gain>0).sum()>=10 and fg>0))
    parts=[]
    z9=projections(ys['copy'],comp,offset)
    spec=read(out/'partitions_frozen.json')
    for name,centers in spec['centers'].items():
        # sklearn stores the fitted centres in float32, JSON represents them exactly.
        kk,seed=map(int,name.split('_'))
        centers=np.array(centers,dtype=np.float32)
        g9=cdist(z9,centers,'sqeuclidean').argmin(1)
        g10=cdist(target_z,centers,'sqeuclidean').argmin(1)
        if (kk,seed)==(K,SEED):
            np.testing.assert_array_equal(g9,g)
            np.testing.assert_array_equal(g10,tg)
        wc=np.bincount(g10,minlength=kk)/len(g10)
        target_means=flexible_means(y,g10,kk)
        assert target_means is not None
        scores={}
        for arm in ('matched_group','matched_shared'):
            stats=[]
            for rows in list(ix)+[np.arange(len(g9))]:
                pm=flexible_means(ys[arm][rows],g9[rows],kk)
                assert pm is not None
                mse=np.mean((pm-target_means)**2,axis=1)
                stats.append([np.sqrt(wc@mse),np.sqrt(mse.mean())])
            scores[arm]=np.array(stats)
        gain=1-scores['matched_group']/scores['matched_shared']
        parts.append(dict(k=kk,seed=seed,weighted_gain=gain[:-1,0].mean(),
            equal_gain=gain[:-1,1].mean(),full_gain=gain[-1].tolist(),
            by_arm={a:v.tolist() for a,v in scores.items()}))
    maxdev=max(max(abs(np.array(m['rms'])-info['budget'])) for a,m in info['arms'].items()
               if a.startswith('matched_'))
    result=dict(scope='Post-hoc direction control. One historical target. No new hidden score.',
        freeze_sha=sha(out/'direction_frozen.json'),main_sha=sha(out/'results.json'),
        partition_sha=sha(out/'partitions_frozen.json'),target_sha=ref['target']['sha256'],
        max_group_rms_difference_from_budget=maxdev,records=records,metrics=metrics,
        full=full,comparisons=comparisons,partitions=parts)
    save(out/'direction_results.json',result)
    print(json.dumps(dict(metrics=metrics,primary=comparisons['matched_group_vs_matched_shared'],
        reverse=comparisons['matched_shared_vs_matched_group'],maxdev=maxdev),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','score'))
    parser.add_argument('--out',type=Path,required=True,help='An early fit output with private/ still present')
    parser.add_argument('--early',type=Path,required=True)
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--target',type=Path)
    args=parser.parse_args()
    out=args.out
    info=out/'direction_frozen.json'
    if args.phase=='freeze':
        if info.exists() or (out/'direction_results.json').exists() or args.target:
            parser.error('Freeze only with early data, in a new run.')
        spec,*_=prepare(out,args.early,args.panel)
        save(info,spec)
    else:
        if (out/'direction_results.json').exists() or not args.target:
            parser.error('Require a target and no existing result.')
        inputs=prepare(out,args.early,args.panel,read(info))
        score(out,args.target,args.panel,*inputs)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
