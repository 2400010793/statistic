"""Evaluate already frozen early quotas. No fitting, tuning or target-based allocation."""
from time import monotonic
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

# Import local modules first. The previous projects include a different evaluate.py.
from summarize import csv_write, csv_read
from evaluate import cli, check_freeze, inputs, materialize
from means import batch_means
from joint_common import (HERE, K, P, KEYS, POOLS, read, save, digest, hash_arrays, project,
                          load_stage, group_means, mean_x)
from measure import Gram, reference, statistics
from allocation_stats import summarize_allocation, ARMS, MODES


def verify_inputs(args):
    add=read(args.out/'allocation_freeze.json')
    assert add['freeze']==digest(args.out/'freeze.json')
    for name,h in add['code'].items():assert digest(HERE/name)==h
    for i,key in enumerate(KEYS):
        case=add['cases'][i]
        assert case['key']==key
        assert digest(args.out/'private'/('allocation_'+key+'.npz'))==case['private_hash']
    manifest,h=check_freeze(args)
    code={n:digest(HERE/n) for n in ('allocation_eval.py','allocation_stats.py',
              'summarize.py','means.py','evaluate.py','measure.py')}
    return manifest,add,dict(allocation=digest(args.out/'allocation_freeze.json'),
               code=code,backend=args.backend,target_sha=h)


def moments(pred,g,ix,target,tw,overall,tot):
    mu=group_means(pred,g)
    bias=tw@np.mean((mu-target)**2,axis=1)
    en=np.add.reduceat(np.square(pred.data,dtype='f8'),pred.indptr[:-1])
    var=(np.bincount(g,weights=en,minlength=K)-tot*(mu**2).sum(1))/(P*(tot-1))
    count,means=batch_means(pred,g,ix)
    assert count.min()>0 and var.min()>0
    weight=count/ix.shape[1]
    assert np.all(count<=tot)
    finite=(1/count-1/tot)@(tw*var)
    loss=np.mean((means-target)**2,axis=2)
    within=loss@tw
    pooled=np.einsum('ij,ijk->ik',weight,means)
    np.testing.assert_allclose(pooled[0],mean_x(pred[ix[0]]),rtol=0,atol=1e-10)
    return dict(within=np.sqrt(within),equal=np.sqrt(loss.mean(1)),
        tv=np.abs(weight-tw).sum(1)/2,pooled=np.sqrt(((pooled-overall)**2).mean(1)),
        bias_mse=np.full(len(ix),bias),sampling_mse=finite,expected_mse=finite+bias,
        within_mse=within,min_rows=count.min(1),missing=(count==0)@tw)


def run(args):
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    manifest,add,head=verify_inputs(args)
    folder=args.out
    target_file=folder/'allocation_summary.json'
    if target_file.exists():raise FileExistsError(target_file)
    dest=folder/'blocks'/'allocation'
    dest.mkdir(parents=True,exist_ok=True)
    x=load_stage(args.source,args.panel)[0]
    y=load_stage(args.target,args.panel)[0]
    clock=monotonic()
    gram=Gram(args.backend)
    output=[]
    for j,key in enumerate(KEYS):
        case=manifest['cases'][j]
        frozen=add['cases'][j]
        m,a,b,idx=inputs(args,case,j,x,y)
        path=dest/(key+'.json')
        if path.exists():
            item=read(path)
            assert item['provenance']==head and item['target_indices']==idx and item['case']==key
            output+=item['rows']
            continue
        zt=project(b,m['v'],m['ctr'])
        gt=cdist(zt,m['centers'],'sqeuclidean').argmin(axis=1)
        target=group_means(b,gt)
        tw=np.bincount(gt,minlength=K)/len(gt)
        overall=mean_x(b)
        np.testing.assert_allclose(tw@target,overall,atol=1e-10)
        g=m['g']
        tot=np.bincount(g,minlength=K)
        assert tot.min()>1 and np.min(tw)>0
        arms=dict(np.load(folder/'private'/('allocation_'+key+'.npz')))
        arms['limited']=m['limited']
        batches=frozen['batches']
        score=np.asarray(frozen['trend'])
        for i,batch in enumerate(batches):
            for name in ARMS:
                ids=arms[name][i]
                cnt=np.bincount(g[ids],minlength=K)
                correct=batch['limited_counts'] if name=='limited' else batch[name]['counts']
                np.testing.assert_array_equal(cnt,correct)
                if name!='limited':assert hash_arrays(m['hold'][ids])==batch[name]['selected_hash']
                assert cnt.min()>=1 and len(np.unique(ids))==2000
                left,right=m['pairs'][i].T
                assert np.all((ids==left)|(ids==right))
                assert np.count_nonzero(left!=ids)==batch['budget']
                assert np.all(score[g[ids[left!=ids]]]>score[g[left[left!=ids]]])
        ids=np.vstack([arms[arm] for arm in ARMS])
        spaces={'pca':(zt,case['band']),'gene':(b,case['band_full'])}
        ref={name:reference(y0,band,gram) for name,(y0,band) in spaces.items()}
        rows=[]
        for mode in MODES:
            pred,_=materialize(a,m,case,mode)
            core=moments(pred,g,ids,target,tw,overall,tot)
            for sp,(y0,band) in spaces.items():
                xx=project(pred,m['v'],m['ctr']) if sp=='pca' else pred
                values=statistics(xx,y0,ids,band,gram,ref[sp])
                for field,col in [('mmd','mmd'),('cov','cov'),('u2','cov_u2'),('inner','inner'),
                                  ('pred_norm','pred_norm'),('pred_u','pred_u')]:
                    core[sp+'_'+field]=values[col]
                for field,val in [('target_norm','raw'),('target_u','u')]:
                    core[sp+'_'+field]=np.full(len(ids),ref[sp][val])
                for t in range(3):core[f'{sp}_mmd_{t}']=values['kernel_batches'][:,t]
            for h0,arm in enumerate(ARMS):
                for i,batch in enumerate(batches):
                    idx0=h0*len(POOLS)+i
                    if arm=='limited':
                        risk=batch['limited_pre_risk']
                        gain=batch['score_target']
                    else:
                        risk=batch[arm]['pre_risk']
                        gain=batch[arm]['score_change']
                    rows.append(dict(split=key,seed=batch['seed'],edit=mode,sample=arm,
                        budget=batch['budget'],gain=gain,pre_risk=risk,**{k:v[idx0] for k,v in core.items()}))
            print(key,mode,round(monotonic()-clock,1),'s',flush=True)
            del pred,xx
        tmp=path.with_suffix('.tmp')
        save(tmp,dict(provenance=head,target_indices=idx,case=key,rows=rows))
        tmp.replace(path)
        output+=rows
    csv_write(folder/'allocation_records.csv',output)
    summary=summarize_allocation(csv_read(folder/'allocation_records.csv'))
    save(target_file,dict(provenance=head,**summary))
    print('Allocation checks',summary['counts_out_of_five'],summary['passes'],flush=True)


if __name__=='__main__':
    parser=cli(__doc__)
    parser.add_argument('--backend',choices=['accelerate','numpy'],default='numpy')
    with threadpool_limits(limits=3):run(parser.parse_args())
