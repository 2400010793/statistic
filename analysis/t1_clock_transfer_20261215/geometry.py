"""Post hoc accounting for the Blood-enriched frozen cluster, never for model choice."""
from pathlib import Path
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from research import HERE, NTRAIN, POOLS, read, save, digest, bracket, auc
from mechanism import cache_verify, cov_w


def split_loss(c,target,u):
    # Project onto the unit-Frobenius matrix u u^T, not onto the entire first PC row.
    err=c-target
    along=u@err@u
    other=err-along*np.outer(u,u)
    norm=np.square(target).sum()
    np.testing.assert_allclose(np.square(err).sum(),along**2+np.square(other).sum(),rtol=1e-12)
    return dict(cov_rel=np.linalg.norm(err)/np.sqrt(norm),mse=np.square(err).sum()/norm,
        variance=u@c@u,target_variance=u@target@u,axis_mse=along**2/norm,
        remainder_mse=np.square(other).sum()/norm)


def main(out):
    f,r=cache_verify(out)
    target_path=out/'geometry.json'
    if target_path.exists():raise FileExistsError(target_path)
    d=np.load(out/'design.npz')
    e=np.load(out/'eval_design.npz')
    a=np.load(out/'private/fit.npz')
    b=np.load(out/'private/eval.npz')
    hpath=out/'private/coarse/main.npz'
    assert digest(hpath)==read(out/'coarse_freeze.json')['cases'][0]['sha']
    coarse=np.load(hpath)
    u9=d['idx9'][NTRAIN:]
    ut=e['idx10'][NTRAIN:]
    g=e['g9']
    gt=e['g10']
    x,y=a['z9'][u9],b['z10'][ut]
    v=x[g==0].mean(0)-x[g!=0].mean(0)
    v/=np.linalg.norm(v)
    cov_target=np.cov(y.T,ddof=1)
    arms=dict(random=d['random'],clock=d['later'],coarse=coarse['high'],reverse=coarse['low'])
    weights=dict(random=a['w'][0],clock=a['w'][1],coarse=bracket(coarse['score'])[1],reverse=bracket(coarse['score'])[2])
    report={}
    primary=read(out/'coarse.json')['cases'][0]['arms']
    for name,sels in arms.items():
        rec=[split_loss(np.cov(x[idx].T,ddof=1),cov_target,v) for idx in sels]
        mean={key:np.mean([row[key] for row in rec]) for key in rec[0]}
        np.testing.assert_allclose(mean['cov_rel'],primary['reverse_coarse' if name=='reverse' else name]['cov_rel'])
        report[name]=dict(pool_mean=mean,values=rec)
        if name!='random':
            ref=report['random']['pool_mean']
            report[name]['axis_share_in_added_mse']=(mean['axis_mse']-ref['axis_mse'])/(mean['mse']-ref['mse'])
    deletion={}
    for key,i,j in [('all',g>=0,gt>=0),('omit_cluster0',g!=0,gt!=0),
                    ('omit_blood',a['a9'][u9]!='Blood',b['a10'][ut]!='Blood')]:
        c=np.cov(y[j].T,ddof=0)
        vals={}
        for arm,w in weights.items():
            prob=w[i]/w[i].sum()
            vals[arm]=np.linalg.norm(cov_w(x[i],prob)-c)/np.linalg.norm(c)
        deletion[key]=dict(source_n=int(i.sum()),target_n=int(j.sum()),cov_rel=vals,
            cost={arm:value/vals['random']-1 for arm,value in vals.items()})
    # The fixed trained partition can also be applied to all released E9.5 rows.
    full_n=int(np.sum(a['g9']==0))
    assert full_n==int((g==0).sum())+int((a['g9'][d['idx9'][:NTRAIN]]==0).sum())
    save(target_path,dict(code=digest(HERE/'geometry.py'),inputs={fn:digest(out/fn) for fn in
         ['results.json','coarse.json','mechanism.json','stress.json']},axis_error=report,
         full_support=dict(all_source_n=len(a['g9']),cluster_n=full_n,unique_cap=full_n/2000),
         exclusion_diagnostic=deletion))
    print('Frobenius projections',[(k,v.get('axis_share_in_added_mse')) for k,v in report.items()])
    print('After deleting cluster from population',deletion['omit_cluster0']['cost'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    with threadpool_limits(limits=2):main(parser.parse_args().out)
