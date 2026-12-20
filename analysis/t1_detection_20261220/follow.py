from capture import *
def uniform(x,idx,m,rule,step,seed,extra):
    z=prediction(x,idx,m,rule,step);ptr=z.indptr
    u=np.random.default_rng(seed).random(len(z.data))
    for pct in ([20,10,30] if extra else [20]):
        v=z.copy();q=np.expm1(z.data.astype('f8'))*(u>=pct/100)
        sm=np.add.reduceat(q,ptr[:-1]);assert sm.min()>0
        v.data=np.log1p(q*np.repeat(1e4/sm,np.diff(ptr))).astype('f4');v.eliminate_zeros()
        assert v.data.min()>0 and np.isfinite(v.data).all()
        yield 'u'+str(pct),v,seed
def go(which,data,start,end):
    assert __debug__ and sha(kit.__file__)==KIT_SHA
    verify(ROOT/'runB')
    file=ROOT/(which+'.csv');rec=json.loads((ROOT/(which+'_receipt.json')).read_text())
    assert sha(file)==rec['table'] and sha(ROOT/'aligned.py')==rec['script']
    m=dict(np.load(ROOT/'runB'/'early.npz',allow_pickle=False))
    x,ct,g=stage(data,'E9.5');x.eliminate_zeros();assert x.data.min()>0
    q=m['cluster_g9'];a=np.bincount(m['cluster_g8']);a=a/a.sum();b=np.bincount(q)/len(q)
    tgt={'current':quotas(b),'trend':quotas(b*(b/a)**.25)}
    rp=np.random.default_rng(2026122051).permutation(len(ct));tp=np.random.default_rng(2026122052).permutation(24979)
    y,_,gg=stage(data,'E10.5');y.eliminate_zeros();assert y.data.min()>0;assert y.shape[0]==24979 and np.array_equal(gg,g) and np.array_equal(g,m['genes'])
    prior=read(file);s=time.time()
    for d in range(start,end):
        if which=='main':R,T,H=build_draw(x,y,d)
        else:R=rp[d*1706:(d+1)*1706];T,H=np.split(tp[d*2498:(d+1)*2498],2)
        offset=d+(0 if which=='main' else 30)
        order=np.random.default_rng(2026122070+offset).permutation(len(q))
        pools=dict(simple=R,**{k:reassign(R,q,order,z)for k,z in tgt.items()})
        r=dense(x[R]);t=dense(y[T])
        de=chunk_de(t,r);pc=dec.PCA(n_components=30,random_state=0).fit(t)
        prv={i['arm']:i for i in prior if int(i['draw'])==d+1}
        rows=[]
        for arm in ('copy','Q00','Q01','Q10','Q11','upper'):
            if arm=='upper':
                idx=H;it=[('base',y[H],0)]
            else:
                pool,rule,step=ARMS[arm];idx=pools[pool]
                it=[('base',prediction(x,idx,m,rule,step),0),*uniform(x,idx,m,rule,step,2026152160+offset,arm=='Q01')]
            assert idhash(idx)==prv[arm]['source_hash']
            for kind,z,seed in it:
                raw=score(dense(z),t,r,de,pc)
                if kind=='base':
                    for k in WEIGHT:assert abs(float(prv[arm][k])-raw[k])<1e-6
                record=dict(batch=which,draw=d+1,arm=arm,mode=kind,seed=seed,ref=idhash(R),source=idhash(idx),target=idhash(T),upper=idhash(H),
                    **get_summary(np.diff(z.indptr)),**{'target_'+k:j for k,j in get_summary(np.diff(y[T].indptr)).items()})
                for k in WEIGHT:record[k]=raw[k]
                rows.append(record)
        assert len(rows)==13
        savecsv(ROOT/f'extra_{which}_{d+1:02}.csv',rows)
        print(which,d+1,round(time.time()-s,1),flush=True)
    verify(ROOT/'runB')
if __name__=='__main__':
    with threadpool_limits(limits=1):go(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
