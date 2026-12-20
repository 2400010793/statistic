from pathlib import Path
import sys,os,time,json,csv
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'research'))
from backtest import *
def read(file):
    with file.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def quotas(p):
    v=1706*p/sum(p);q=np.floor(v).astype(int)
    q[np.argsort(-(v-q),kind='stable')[:1706-q.sum()]]+=1
    assert q.sum()==1706
    return q
def reassign(R,labels,order,want):
    z=R.copy();remain=order[~np.isin(order,R)]
    keep=np.ones(len(R),dtype=bool);incoming=[]
    for k,n in enumerate(want):
        current=np.flatnonzero(labels[R]==k)
        keep[current[n:]]=False
        if len(current)<n:incoming.extend(remain[labels[remain]==k][:n-len(current)])
    z[~keep]=incoming
    assert np.array_equal(np.bincount(labels[z],minlength=len(want)),want)
    assert len(np.unique(z))==len(R) and np.sum(z!=R)==np.sum(abs(np.bincount(labels[R],minlength=len(want))-want))//2
    return z
def run(which,data):
    assert __debug__ and which in ('main','disjoint') and sha(kit.__file__)==KIT_SHA
    verify(ROOT/'runB')
    m=dict(np.load(ROOT/'runB'/'early.npz',allow_pickle=False))
    x,ct,g=stage(data,'E9.5')
    assert np.array_equal(m['genes'],g) and np.array_equal(m['labels9'],np.unique(ct,return_inverse=True)[1])
    q=m['cluster_g9'];a=np.bincount(m['cluster_g8']);a=a/a.sum();b=np.bincount(q)/len(q)
    tgt={'current':quotas(b),'trend':quotas(b*(b/a)**.25)}
    rp=np.random.default_rng(2026122051).permutation(len(ct));tp=np.random.default_rng(2026122052).permutation(24979)
    splits=[]
    for d in range(12 if which=='main' else 9):
        if which=='main':R,T,H=build_draw(x,np.empty((24979,0)),d)
        else:
            R=rp[d*1706:(d+1)*1706];T,H=np.split(tp[d*2498:(d+1)*2498],2)
        assert len(set(R))==1706 and len(set(T)|set(H))==2498
        order=np.random.default_rng(2026122070+d+(0 if which=='main' else 30)).permutation(len(q))
        pools={k:reassign(R,q,order,z) for k,z in tgt.items()}
        splits.append((dict(simple=R,**pools),T,H))
    if which=='disjoint':
        assert len(set(np.concatenate([z[0]['simple'] for z in splits])))==9*1706
        assert len(set(np.concatenate([np.r_[j,k] for _,j,k in splits])))==9*2498
    y,_,gg=stage(data,'E10.5');assert y.shape[0]==24979 and np.array_equal(gg,g)
    old=read(ROOT/'previous_raw.csv');rows=[];start=time.time()
    for d,(pools,T,H)in enumerate(splits):
        R=pools['simple']; r=dense(x[R]); t=dense(y[T])
        de=chunk_de(t,r);pc=dec.PCA(n_components=30,random_state=0).fit(t)
        cur=[];ratio_denom=np.std(kit.pseudobulk(t)-kit.pseudobulk(r))
        for key in ['upper',*ARMS]:
            if key=='upper':ids=H;p=dense(y[H]);pool='heldhalf'
            else:
                pool,rule,step=ARMS[key];ids=pools[pool];p=dense(prediction(x,ids,m,rule,step))
                assert np.isfinite(p).all() and p.min()>=0 and p.shape==r.shape
                if key=='copy':assert np.array_equal(r,p)
            z=score(p,t,r,de,pc)
            ratio=float(np.std(kit.pseudobulk(p)-kit.pseudobulk(r))/ratio_denom)
            assert all(np.isfinite(z[k])for k in WEIGHT)
            if which=='main' and key in PRIMARY+['upper']:
                name='upper_half'if key=='upper'else 'aligned_'+key
                prev=next(v for v in old if int(v['draw'])==d+1 and v['arm']==name)
                assert prev['ref_hash']==idhash(R) and prev['target_hash']==idhash(T) and prev['source_hash']==idhash(ids)
                for k in WEIGHT:assert abs(float(prev[k])-z[k])<1e-6
            cur.append(dict(batch=which,draw=d+1,arm=key,source=pool,n=len(ids),replaced=int(np.sum(ids!=R))if key!='upper'else -1,
              source_hash=idhash(ids),ref_hash=idhash(R),T=idhash(T),H=idhash(H),relative_sd=ratio,zero_rule=int(ratio<.01),
              **{k:z[k]for k in [*WEIGHT,'des_hits','des_raw','des_null','n_up','n_down']}))
            del p
        upper,low=cur[:2];assert low['arm']=='copy' and upper['arm']=='upper'
        for z in cur:
            total=0
            for k,w in WEIGHT.items():
                lower=k in ('mmd','css')
                assert (upper[k]<low[k] if lower else upper[k]>low[k])
                s=100*kit.skill(z[k],low[k],upper[k],lower_is_better=lower);total+=w*s
                if z['arm']=='copy':assert s==50
                if z['arm']=='upper':assert s==100
                z[k+'_skill']=s
            z['total']=total
        rows.extend(cur)
        savecsv(ROOT/(which+'.csv'),rows)
        print(which,d+1,round(time.time()-start,2),'s',len(rows),flush=True)
    verify(ROOT/'runB')
    write(ROOT/(which+'_receipt.json'),dict(model=sha(ROOT/'runB'/'early.npz'),kit=KIT_SHA,design=sha(ROOT/'design.md'),script=sha(__file__),table=sha(ROOT/(which+'.csv')),rows=len(rows)))
if __name__=='__main__':
    with threadpool_limits(limits=2):run(sys.argv[1],Path(sys.argv[2]))
