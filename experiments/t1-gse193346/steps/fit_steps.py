"""Reconstruct the original external groups using only the three early ages."""
import numpy as np
import json
from threadpoolctl import threadpool_limits
from fit_ext import load, STAGES, f, P, K, sha
from score_ext import save

def halves(x,g,seed):
    rng=np.random.default_rng(seed)
    return np.stack([np.stack([np.asarray(x[jj].sum(0,dtype='f8')).ravel()/len(jj)
        for jj in np.array_split(rng.permutation(np.flatnonzero(g==k)),2)]) for k in range(K)]).transpose(1,0,2).copy(order="C")

def run():
    rec=json.loads((P/'frozen/locked.json').read_text())
    assert all(sha(P/k)==v for k,v in rec['files'].items())
    assert sha(P/'score_ext.py')==(P/'score.sha256').read_text().split()[0]
    old=np.load(P/'frozen/fit.npz')
    x=[load(s) for s in STAGES]
    rng=np.random.default_rng(f.SEED)
    sample=np.vstack([f.normalize_log(z[rng.choice(z.shape[0],min(1500,z.shape[0]),replace=False)]) for z in x[:2]])
    pc=f.PCA(20,svd_solver='randomized',random_state=f.SEED).fit(sample)
    km=f.KMeans(K,n_init=10,random_state=f.SEED).fit(pc.transform(sample))
    g=[f.assign(z,pc,km)for z in x]
    assert [np.bincount(v).tolist() for v in g]==rec['counts']
    assert np.array_equal(g[2],old['group'])
    a,b,c=[f.group_means(z,i) for z,i in zip(x,g)]
    for m,key in ((b,'b'),(c,'c')): np.testing.assert_array_equal(m,old[key])
    dot=lambda u,v:np.einsum('kg,kg->k',u,v)
    ols=dot(b-a,c-b)/dot(b-a,b-a)
    raw=[];den=[]
    for j in range(100):
        h=halves(x[1],g[1],f.SEED+j)
        if j==0:np.testing.assert_array_equal(h,f.split_means(x[1],g[1]))
        u=h-a
        num=np.einsum('ikg,ikg->k',u,c-h[::-1])/2
        en=dot(u[0],u[1]);den.append(en)
        val=np.divide(num,en,where=en>0,out=np.zeros_like(en))
        np.testing.assert_array_equal(np.clip(val,0,.5),f.step_sizes(a,h,c))
        raw.append(val)
    raw=np.array(raw);clipped=np.clip(raw,0,.5)
    first=clipped[0];whole=np.clip(ols,0,.5);avg=clipped.mean(0)
    np.testing.assert_array_equal(first,old['steps'])
    print('g ols_raw split_raw split100_mean split100_sd')
    print(np.c_[np.arange(K),ols,raw[0],avg,clipped.std(0)].round(5),flush=True)
    print('nonpositive denominator',int((np.array(den)<=0).sum()))
    coeff={'copy':np.zeros(K),'once':first,'decay':first+first**2,'twice':first*2,
           'one':np.ones(K),'linear':np.full(K,2.0)}
    for key,top in [('cap10',.1),('cap25',.25),('cap40',.4),('cap100',1),('uncapped',np.inf)]:
        coeff[key]=np.clip(raw[0],0,top)
    coeff['signed']=np.minimum(raw[0],.5)
    for key,t in [('ols',whole),('avg',avg)]:
        coeff[key]=t;coeff[key+'_decay']=t+t**2;coeff[key+'_twice']=t*2
    for j in range(1,12):coeff[f'seed{j:02}']=clipped[j]
    save(P/'group_steps.csv',[dict(group=k,n14=rec['counts'][0][k],n15=rec['counts'][1][k],n16=rec['counts'][2][k],
        quota=rec['current'][k],ols_raw=ols[k],split_raw=raw[0,k],split_sd=clipped[:,k].std(),**{key:v[k]for key,v in coeff.items()})for k in range(K)])
    save(P/'repeats.csv',[dict(seed=f.SEED+j,group=k,den=den[j][k],raw=raw[j,k],clipped=clipped[j,k])for j in range(100)for k in range(K)])
    # Calculate how much of the correction is attenuated by the common per-gene cap.
    support=np.stack([np.asarray((x[2][g[2]==k]>0).sum(0)).ravel()for k in range(K)])
    gain=np.divide(c-b,c,out=np.zeros_like(c),where=c>0)
    summary=[]
    for name,v in coeff.items():
        edit=v[:,None]*gain
        clipped_gain=np.clip(edit,-.2,.2)
        summary.append(dict(key=name,groups_changed=int((v!=first).sum()),rows_affected=int(np.array(rec['current'])@(v!=first)),
           planned_beta=np.average(v,weights=rec['current']),sat_frac=support[np.abs(edit)>.2].sum()/support.sum(),
           avg_abs_gain=np.sum(np.abs(clipped_gain)*support)/support.sum()))
    save(P/'gain_checks.csv',summary)
    (P/'beta.json').write_text(json.dumps({k:v.tolist()for k,v in coeff.items()},indent=1))
    (P/'audit_pre.json').write_text(json.dumps({k:sha(P/k)for k in ['design.md','fit_steps.py','beta.json','score_ext.py','core_metrics.py','frozen/fit.npz','frozen/adjusted.npz']},indent=1))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
