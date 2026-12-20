from aligned import *
def get_summary(n):
    return dict(nz_mean=float(np.mean(n)),nz_sd=float(np.std(n)),p05=float(np.percentile(n,5)),p95=float(np.percentile(n,95)))
def generate(x,ids,m,rule,step,seed,extra):
    z=prediction(x,ids,m,rule,step)
    old=x[ids]
    assert np.array_equal(z.indices,old.indices) and np.array_equal(z.indptr,old.indptr)
    ptr=z.indptr; n=np.diff(ptr)
    yield 'base',z,0
    depth=1e4/np.minimum.reduceat(np.expm1(old.data.astype('f8')),ptr[:-1])
    assert np.isfinite(depth).all() and min(depth)>0
    q=np.expm1(z.data.astype('f8'));s=np.add.reduceat(q,ptr[:-1])
    lam=q*np.repeat(depth/s,n)
    def convert(a):
        v=z.copy()
        sm=np.add.reduceat(a,ptr[:-1]);assert min(sm)>0
        v.data=np.log1p(a*np.repeat(1e4/sm,n)).astype('f4')
        v.eliminate_zeros()
        assert np.isfinite(v.data).all() and min(np.diff(v.indptr))>0 and v.data.min()>0
        np.testing.assert_allclose(np.add.reduceat(np.expm1(v.data.astype('f8')),v.indptr[:-1]),1e4,rtol=1e-5)
        return v
    counts=np.random.default_rng(seed).poisson(lam)
    yield 'pois',convert(counts),seed
    if extra:
        mask=counts>0
        yield 'mask',convert(q*mask),seed
        rng=np.random.default_rng(seed+10000);r=mask.copy()
        for i,j in zip(ptr[:-1],ptr[1:]):rng.shuffle(r[i:j])
        assert np.array_equal(np.add.reduceat(r,ptr[:-1]),np.add.reduceat(mask,ptr[:-1]))
        yield 'random',convert(q*r),seed+10000
        yield 'repeat',convert(np.random.default_rng(seed+20000).poisson(lam)),seed+20000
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
        for arm in ('Q01','copy','Q00','Q10','Q11','cluster','labels50'):
            pool,rule,step=ARMS[arm];idx=pools[pool];v=prv[arm]
            assert (idhash(idx),idhash(R),idhash(T),idhash(H))==(v['source_hash'],v['ref_hash'],v['T'],v['H'])
            for kind,z,seed in generate(x,idx,m,rule,step,2026122160+offset,arm=='Q01'):
                if kind=='base' and arm not in ('copy','Q01'):raw={k:float(v[k]) for k in WEIGHT}
                else:
                    raw=score(dense(z),t,r,de,pc)
                    if kind=='base':
                        for k in WEIGHT:assert abs(float(v[k])-raw[k])<1e-6,(k,raw[k],v[k])
                record=dict(batch=which,draw=d+1,arm=arm,mode=kind,seed=seed,ref=idhash(R),source=idhash(idx),target=idhash(T),upper=idhash(H),
                    **get_summary(np.diff(z.indptr)),**{'target_'+k:j for k,j in get_summary(np.diff(y[T].indptr)).items()})
                total=0.
                for k,w in WEIGHT.items():
                    record[k]=raw[k];record[k+'_skill']=100*kit.skill(raw[k],float(prv['copy'][k]),float(prv['upper'][k]),lower_is_better=k in ('css','mmd'))
                    total+=w*record[k+'_skill']
                if kind=='base':assert abs(total-float(v['total']))<.001
                record['total']=total;rows.append(record);del z
        assert len(rows)==17
        savecsv(ROOT/f'{which}_{d+1:02}.csv',rows)
        print(which,d+1,round(time.time()-s,1),[round(a['total'],2)for a in rows[:7]],flush=True)
    verify(ROOT/'runB')
if __name__=='__main__':
    with threadpool_limits(limits=1):go(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
