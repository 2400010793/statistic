"""Score frozen summaries against the entire historical target. No fitting here."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from core import (HERE, ARMS, SEEDS, read_stage, annotations, group_means, norm,
                  count_groups, quotas, sha, save)


def off_diagonal(k):
    n=len(k)
    return (k.sum()-np.trace(k))/(n*(n-1))


def kernel(a,b,bandwidth):
    return np.exp(cdist(a,b,'sqeuclidean') / (-2 * bandwidth))


def paired(records, label, base, metric='within'):
    r = {(i['arm'], i['seed']):i for i in records}
    values = [1-r[label,s][metric]/r[base,s][metric] for s in SEEDS]
    return dict(mean=float(np.mean(values)), min=min(values), max=max(values),
                wins=int(sum(v>0 for v in values)), per_pool=values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path, required=True)
    p.add_argument('--panel',type=Path, required=True)
    p.add_argument('--target',type=Path,required=True)
    args = p.parse_args()
    out=args.out
    if (out/'results.json').exists():
        p.error('A completed result already exists. Use a fresh run.')
    fit = json.loads((out/'fit.json').read_text())
    for rel,h in fit['frozen_hashes'].items():
        assert sha(out/rel)==h, rel
    for rel,h in fit['code'].items():
        assert sha(HERE/rel)==h, rel
    assert fit['steps']==ARMS and fit['source_seeds']==SEEDS
    assert sha(args.panel)==fit['input_hashes'][args.panel.name]
    design = np.load(out/'sampling.npz',allow_pickle=False)
    model = np.load(out/'private/model.npz',allow_pickle=False)
    g9,b = model['groups'], model['middle']
    n9=count_groups(g9)
    source_mean=(n9/n9.sum())@b
    pools = design['sources']
    assert np.array_equal(g9[pools],design['source_groups'])
    # This is the first point in either process at which the target is read.
    target_sha=sha(args.target)
    y,ann,info=read_stage(args.target,args.panel)
    comp,mu,centers=model['components'],model['pca_mean'],model['centers']
    comp=np.ascontiguousarray(comp)
    offset=mu.reshape(1,-1) @ comp.T
    groups=np.concatenate([cdist(norm(y[i:i+256])@comp.T-offset, centers,'sqeuclidean').argmin(1)
                           for i in range(0,y.shape[0],256)])
    n10=count_groups(groups)
    w=n10/n10.sum()
    c=group_means(y,groups)
    target_mean=w@c
    actual=target_mean-source_mean
    zt=y@comp.T-offset
    cov=np.cov(zt.T,ddof=1)
    sample=np.random.default_rng(20261215).permutation(len(zt))[:6000].reshape(3,2000)
    assert np.unique(sample).size==6000
    np.savez_compressed(out/'evaluation.npz',mmd_subsets=sample,target_group=groups)
    band=fit['bandwidth_squared']
    yy=[off_diagonal(kernel(zt[ix],zt[ix],band)) for ix in sample]
    ann_by_group=annotations(ann,groups)
    del y
    risk,records={},[]
    for arm in ARMS:
        with np.load(out/'private'/f'{arm}.npz',allow_pickle=False) as f:
            full,var,z,means,edit = [f[key] for key in ('full','variance','projected','means','edit_rms')]
        full_loss=((full-c)**2).mean(axis=1)
        residual=w@full_loss
        risk[arm]=dict(full_group_mse=full_loss.tolist(),residual_mse=residual,
                       full_equal_mse=float(full_loss.mean()),sizes={})
        for m in (1000,2000,5000,len(g9)):
            q=quotas(n9,m)
            sampling=(1/q-1/n9)*var
            smse=w@sampling
            risk[arm]['sizes'][m]=dict(quotas=q.tolist(),sampling_by_group=sampling.tolist(),
              sampling_mse=smse,share=smse/(smse+residual),root_expected_mse=np.sqrt(smse+residual),
              equal_root_expected_mse=np.sqrt((sampling+full_loss).mean()))
        for i,(seed,rows) in enumerate(zip(SEEDS,pools)):
            pred=means[i]
            q=count_groups(g9[rows])
            assert np.array_equal(q,quotas(n9,len(rows)))
            average=(q/q.sum())@pred
            delta=average-source_mean
            group_loss=((pred-c)**2).mean(axis=1)
            err=w@group_loss
            zp=z[rows]
            xx=off_diagonal(kernel(zp,zp,band))
            batches=[xx+v-2*kernel(zp,zt[sub],band).mean() for v,sub in zip(yy,sample)]
            records.append(dict(arm=arm,seed=seed,within=np.sqrt(err),equal=np.sqrt(group_loss.mean()),
                pooled=np.sqrt(((average-target_mean)**2).mean()),
                cosine=(delta@actual)/(np.linalg.norm(delta)*np.linalg.norm(actual)),
                mmd2=float(np.mean(batches)),cov_rel=np.linalg.norm(np.cov(zp.T,ddof=1)-cov)/np.linalg.norm(cov),
                rms_edit=edit[i],mmd_batches=batches,group_mse=group_loss.tolist(),
                leave_one_out=np.sqrt((err-w*group_loss)/(1-w)).tolist()))
        print('Evaluated',arm,flush=True)
    summary={}
    for arm in ARMS:
        group=[r for r in records if r['arm']==arm]
        summary[arm]={key:float(np.mean([r[key] for r in group]))
                      for key in ('within','equal','pooled','cosine','mmd2','cov_rel','rms_edit')}
    comparisons={f'{arm}_vs_{base}':paired(records,arm,base) for arm,base in (
        ('forward','copy'),('forward','reverse'),('larger','forward'),('larger','copy'),('reverse','copy'))}
    comparisons['forward_vs_copy_equal']=paired(records,'forward','copy','equal')
    primary=comparisons['forward_vs_copy']
    gate=(primary['mean']>=.001 and primary['wins']>=10 and summary['forward']['within']<summary['reverse']['within'])
    def mat(arm,key):
        return np.array([r[key] for r in records if r['arm']==arm])
    contribution=w*(mat('copy','group_mse')-mat('forward','group_mse')).mean(0)
    np.testing.assert_allclose(contribution.sum(),(mat('copy','within')**2-mat('forward','within')**2).mean(),atol=1e-14)
    leave=1-mat('forward','leave_one_out')/mat('copy','leave_one_out')
    np.testing.assert_allclose(b,np.load(out/'private/copy.npz')['full'],atol=1e-12)
    assert target_sha==sha(args.target)
    result=dict(scope='Retrospective historical E10.5. Fixed-step fits used E8.5/E9.5 only. No official score.',
        target=dict(sha256=target_sha,profile=info,counts=n10.tolist(),weights=w.tolist(),by_cluster=ann_by_group),
        fit_sha256=sha(out/'fit.json'),eval_script_sha256=sha(Path(__file__)),
        evaluation_sha256=sha(out/'evaluation.npz'),metrics=summary,comparisons=comparisons,
        decision=dict(fixed_small_step_supported=bool(gate),larger_worse=bool(summary['larger']['within']>summary['forward']['within'])),
        paired_group_mse_gain=contribution.tolist(),leave_k_out_gain_mean=leave.mean(0).tolist(),
        leave_k_out_wins=(leave>0).sum(0).tolist(),risk=risk,records=records)
    save(out/'results.json',result)
    print(json.dumps(dict(means=summary,decision=result['decision'],primary=primary),indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
