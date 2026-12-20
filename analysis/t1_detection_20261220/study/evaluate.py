"""Stage 2. Freeze validation and estimation of the paired risks, without re-fitting."""
from common import *
import argparse
def kernel_cov(mat,dx,dy,bw):
    assert mat.shape==(len(dx),len(dy))
    sumsq=float(np.einsum('ij,ij->',mat,mat))
    r=mat.sum(1);c=mat.sum(0);n,m=mat.shape
    norm=(sumsq-r@r/m-c@c/n+float(r.sum())**2/(n*m))/((n-1)*(m-1))
    mat*=-2.;mat+=dx[:,None];mat+=dy[None,:]
    assert mat.min()>-1e-5
    np.maximum(mat,0,out=mat);mat*=-.5/bw
    return float(np.exp(mat,out=mat).mean()),float(norm)
def within(a,bw,backend):
    k=gram(a,a,backend)
    diag=np.diag(k).copy()
    return (diag,*kernel_cov(k,diag,diag,bw))
def check_numeric(backend):
    a=np.random.default_rng(72163).normal(size=(31,101));b=np.random.default_rng(2103).normal(size=(37,101))
    for x in (a,b):np.testing.assert_allclose(gram(a,x,backend),a@x.T,atol=2.e-11)
    bw=137.
    u,kx,xx=within(a,bw,backend);v,ky,yy=within(b,bw,backend)
    kxy,xy=kernel_cov(gram(a,b,backend),u,v,bw)
    calc=lambda x,y:np.exp(-((x[:,None,:]-y[None,:,:])**2).sum(2)/(2*bw)).mean()
    np.testing.assert_allclose([kx,ky,kxy],[calc(a,a),calc(b,b),calc(a,b)],atol=1e-13)
    ca=np.cov(a.T);cb=np.cov(b.T);np.testing.assert_allclose([xx,yy,xy],[np.sum(ca*ca),np.sum(cb*cb),np.sum(ca*cb)],rtol=2e-11)
def verify(run):
    for k,v in json.loads((run/'freeze.json').read_text()).items():
        assert sha((run if k in ('design.json','early.npz') else HERE)/k)==v,k
def pair(data,run,backend):
    verify(run)
    assert not (run/'paired.csv').exists()
    check_numeric(backend)
    model=dict(np.load(run/'early.npz',allow_pickle=False))
    bw=float(model['bandwidth2'])
    x,t,g=stage(data,'E9.5')
    assert np.array_equal(g,model['genes'])
    assert np.array_equal(np.unique(t,return_inverse=True)[1],model['labels9'])
    y,u,gg=stage(data,'E10.5');assert np.array_equal(g,gg)
    truth=np.asarray(y.sum(axis=0,dtype=np.float64)).ravel()/y.shape[0]
    slices=np.array_split(np.random.default_rng(2026121920).permutation(y.shape[0]),TRIALS)
    assert len(np.unique(np.concatenate(slices)))==y.shape[0]
    results=[]
    start=time.time()
    for f,block in enumerate(slices):
        target=np.ascontiguousarray(y[block].toarray(),dtype='f8');dy,ky,yy=within(target,bw,backend)
        for name,(pool,rule,step) in ARMS.items():
            idx=model[pool][f];z=prediction(x,idx,model,rule,step); pred=np.ascontiguousarray(z.toarray(),dtype='f8')
            rmse=float(np.sqrt(np.mean((pred.mean(0)-truth)**2)))
            dx,kx,xx=within(pred,bw,backend)
            kxy,xy=kernel_cov(gram(pred,target,backend),dx,dy,bw)
            mmd=kx+ky-2*kxy
            cov=float(np.sqrt((xx+yy-2*xy)/yy))
            assert mmd>0 and min(cov,rmse)>0
            changed=int(np.count_nonzero(np.diff((z-x[idx]).indptr)))
            results.append(dict(trial=f+1,arm=name,pool=pool,step=step,n=len(idx),n_target=len(block),changed=changed,rmse=rmse,mmd2=mmd,cov=cov))
            if f==0: print(name,changed,round(rmse,7),round(mmd,8),round(cov,6),flush=True)
            del pred,z
        del target
        savecsv(run/'progress.csv',results)
        print('finished batch',f+1,'elapsed seconds',round(time.time()-start,2),flush=True)
    verify(run)
    assert len(results)==len(ARMS)*TRIALS
    (run/'progress.csv').rename(run/'paired.csv')
    write(run/'metric_info.json',{'backend':backend,'eval_sha256':sha(__file__),'freeze_sha256':sha(run/'freeze.json'),'reference_blocks':[len(s) for s in slices],'n_rows':len(results)})
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('data',type=Path);parser.add_argument('run',type=Path)
    parser.add_argument('--backend',default='numpy',choices=['numpy','accelerate']);args=parser.parse_args()
    with threadpool_limits(limits=2): pair(args.data,args.run,args.backend)

