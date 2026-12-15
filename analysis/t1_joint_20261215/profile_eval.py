"""Evaluate the profile ablation and compare an independent recomputation of risk."""
from time import monotonic
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from summarize import csv_write, csv_read
from evaluate import cli, check_freeze, inputs
from allocation_eval import moments
from measure import Gram, reference, statistics
from joint_common import (HERE, KEYS, K, POOLS, load_stage, group_means, mean_x, hash_arrays,
                          save, read, digest, project)
from profile_stats import FIELDS, profile_summary


def main(args):
    if not __debug__:raise RuntimeError('Assertions required')
    path=args.out/'profile_summary.json'
    if path.exists():raise FileExistsError(path)
    cfg=read(args.out/'profile_freeze.json')
    for n,h in cfg['code'].items():assert digest(HERE/n)==h
    a=read(args.out/'allocation_freeze.json')
    assert cfg['allocation']==digest(args.out/'allocation_freeze.json')
    assert a['freeze']==digest(args.out/'freeze.json')
    f,target=check_freeze(args)
    head=dict(freeze=digest(args.out/'profile_freeze.json'),target=target,backend=args.backend,
       code={n:digest(HERE/n) for n in ('allocation_eval.py','profile_eval.py','measure.py',
                                      'evaluate.py','profile_stats.py')})
    p=args.out/'blocks'/'profile'
    p.mkdir(exist_ok=True,parents=True)
    x,y=[load_stage(file,args.panel)[0] for file in (args.source,args.target)]
    gram=Gram(args.backend)
    full=[]
    elapsed=monotonic()
    for j,key in enumerate(KEYS):
        file=p/(key+'.json')
        if file.exists():
            check=read(file)
            assert check['provenance']==head
            full+=check['rows']
            continue
        m,source,truth,idx=inputs(args,f['cases'][j],j,x,y)
        g=m['g']
        opt=args.out/'private'/('profile_'+key+'.npz')
        base=args.out/'private'/('allocation_'+key+'.npz')
        assert digest(opt)==cfg['cases'][j]['private_hash']
        assert digest(base)==a['cases'][j]['private_hash']
        ids=np.vstack([np.load(opt)['ids'],np.load(base)['risk']])
        for i,r in enumerate(cfg['cases'][j]['batches']):
            given=ids[i]
            left,right=m['pairs'][i].T
            assert len(np.unique(given))==2000 and np.all((given==left)|(given==right))
            assert hash_arrays(m['hold'][given])==r['selected_hash']
            np.testing.assert_array_equal(np.bincount(g[given],minlength=K),r['counts'])
            assert np.count_nonzero(given!=left)==r['budget']
            assert np.count_nonzero(given!=ids[i+len(POOLS)])==r['changed_from_risk']
        zt=project(truth,m['v'],m['ctr'])
        gt=cdist(zt,m['centers'],'sqeuclidean').argmin(1)
        result=moments(source,g,ids,group_means(truth,gt),np.bincount(gt,minlength=K)/len(gt),
                       mean_x(truth),np.bincount(g,minlength=K))
        for sp,Y,band in [('gene',truth,f['cases'][j]['band_full']),('pca',zt,f['cases'][j]['band'])]:
            ref=reference(Y,band,gram)
            X=source if sp=='gene' else project(source,m['v'],m['ctr'])
            stat=statistics(X,Y,ids,band,gram,ref)
            for k,col in [('mmd','mmd'),('cov','cov'),('u2','cov_u2'),('inner','inner'),
                          ('pred_norm','pred_norm'),('pred_u','pred_u')]:
                result[sp+'_'+k]=stat[col]
            for k,col in [('target_norm','raw'),('target_u','u')]:
                result[sp+'_'+k]=np.full(len(ids),ref[col])
            for t in range(3):result[f'{sp}_mmd_{t}']=stat['kernel_batches'][:,t]
        rows=[dict(split=key,seed=POOLS[i%len(POOLS)],sample=('profile' if i<len(POOLS) else 'risk'),
                   edit='raw',**{k:v[i] for k,v in result.items()}) for i in range(len(ids))]
        tmp=file.with_suffix('.tmp')
        save(tmp,dict(provenance=head,indices=idx,rows=rows))
        tmp.replace(file)
        full+=rows
        print('Scored',key,round(monotonic()-elapsed,1),flush=True)
    ref={(r['split'],r['seed']):r for r in csv_read(args.out/'allocation_records.csv')
         if r['sample']=='risk' and r['edit']=='raw'}
    arr=[abs(r[k]-ref[r['split'],r['seed']][k]) for r in full if r['sample']=='risk' for k in FIELDS]
    assert len(arr)==600 and max(arr)<1e-9
    csv_write(args.out/'profile_records.csv',[r for r in full if r['sample']=='profile'])
    summary=profile_summary(args.out)
    save(path,dict(provenance=head,repeated=dict(n=len(arr),max_error=max(arr)),**summary))
    print('Profile gate',summary['count'],summary['passes'],flush=True)


if __name__=='__main__':
    p=cli(__doc__)
    p.add_argument('--backend',choices=['accelerate','numpy'],default='numpy')
    with threadpool_limits(limits=3):main(p.parse_args())
