"""Sample-space Gram identities for all-feature means, kernel and covariance risk."""
import itertools
import numpy as np
from scipy.sparse import issparse


class Gram:
    """Use standard double precision on every platform. Native BLAS on macOS is optional."""
    def __init__(self, backend='numpy'):
        self.backend = backend
        if backend=='numpy':
            return
        if backend!='accelerate':
            raise ValueError(backend)
        import ctypes as ct
        import ctypes.util
        path=ctypes.util.find_library('Accelerate')
        if not path:raise RuntimeError('Use --backend numpy on this machine.')
        self.lib=ct.CDLL(path)
        self.matmul=self.lib.cblas_dgemm
        I,D=ct.c_int,ct.c_double
        A=np.ctypeslib.ndpointer('float64',ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
        self.matmul.argtypes=[I,I,I,I,I,I,D,A,I,A,I,D,A,I]
        self.matmul.restype=None

    def __call__(self, a,b):
        if issparse(a):
            assert issparse(b)
            # Densify only two row blocks. Never materialize the full cells-by-genes array.
            out=np.empty((a.shape[0],b.shape[0]),dtype='f8')
            tile=1100
            for i in range(0,a.shape[0],tile):
                left=a[i:i+tile].astype('f8').toarray()
                for j in range(0,b.shape[0],tile):
                    if a is b and j>i:break
                    right=left if a is b and i==j else b[j:j+tile].astype('f8').toarray()
                    block=self(left,right)
                    out[i:i+tile,j:j+tile]=block
                    if a is b and i>j:out[j:j+tile,i:i+tile]=block.T
                    del right,block
                del left
            return out
        assert a.shape[1]==b.shape[1] and a.dtype==b.dtype==np.float64
        if self.backend=='numpy' or a.shape[1]<128:return a@b.T
        a=np.ascontiguousarray(a)
        b=np.ascontiguousarray(b)
        assert 0<min(len(a),len(b),a.shape[1]) and max(len(a),len(b),a.shape[1])<2**31
        mat=np.empty((len(a),len(b)),dtype='f8')
        # CBLAS row-major, A not transposed, B transposed, zero initial value.
        self.matmul(101,111,112,len(a),len(b),a.shape[1],1.,a,a.shape[1],b,b.shape[1],0.,mat,len(b))
        return mat


def kernel(k,xx,yy,bw):
    d=xx[:,None]+yy[None,:]-2*k
    assert np.min(d)>-1e-6
    d=np.maximum(d,0.,out=d)
    d*=-.5/bw
    return np.exp(d,out=d)


def norm_cov(n,total,ss,diag_sum,sq_rows,centered_diag_sq):
    """||sample covariance||_F^2 and U-statistic using four distinct indices."""
    assert n>3
    norm=ss-2*sq_rows/n+total**2/n**2
    tr=diag_sum-total/n
    raw=norm/((n-1)**2)
    u=(norm-n*centered_diag_sq/(n-2)+tr**2/((n-1)*(n-2)))/(n*(n-3))
    assert np.all(np.asarray(raw)>0)
    return raw,u


def reference(y,bw,gram,batch=2000,nblocks=3):
    """Compute all target terms once, retaining at most batch by len(y) values."""
    n=y.shape[0]
    assert batch*nblocks<=n and batch>=2
    diag=(np.add.reduceat(np.square(y.data,dtype='f8'),y.indptr[:-1]) if issparse(y) else np.einsum('ij,ij->i',y,y))
    rows=np.zeros(n)
    sq=0.
    block_k=[]
    for i in range(0,n,batch):
        j=min(i+batch,n)
        cross=gram(y[i:j],y[:j])
        own=cross[:,i:j]
        # Previous blocks are reused by symmetry.
        if i>0:
            prev=cross[:,:i]
            rows[:i]+=np.sum(prev,axis=0)
            sq+=np.einsum('ij,ij->',prev,prev)
            del prev
        rows[i:j]+=np.sum(cross,axis=1)
        sq+=np.einsum('ij,ij->',cross,cross)
        if i<nblocks*batch:
            k=kernel(own,diag[i:j],diag[i:j],bw)
            block_k.append((np.sum(k)-np.trace(k))/(batch*(batch-1)))
        del own,cross
    total=rows.sum()
    d=diag-2*rows/n+total/n**2
    raw,u=norm_cov(n,total,sq,diag.sum(),rows@rows,d@d)
    assert raw>0 and u>0
    return dict(diag=diag,raw=raw,u=u,kernels=np.array(block_k),batch=batch,blocks=nblocks)


def statistics(x,y,selectors,bw,gram,ref,batch_rows=960):
    """Loss per prediction. Index masks permit many paired predictions from one source Gram."""
    m=y.shape[0]
    n=selectors.shape[1]
    nsets=len(selectors)
    mask=np.zeros((nsets,x.shape[0]))
    mask[np.arange(nsets)[:,None],selectors]=1.
    assert n>3 and np.all(mask.sum(1)==n)
    # Prediction self terms.
    xx=gram(x,x)
    diag=np.diag(xx).copy()
    rows=mask@xx
    total=np.einsum('ij,ij->i',rows,mask)
    row_sq=np.sum(rows**2*mask,axis=1)
    dd=diag-2*rows/n+total[:,None]/n**2
    d_sq=np.sum(dd**2*mask,axis=1)
    sq=np.einsum('ij,ij->i',mask@(xx**2),mask)
    raw,u=norm_cov(n,total,sq,mask@diag,row_sq,d_sq)
    kg=kernel(xx,diag,diag,bw)
    del xx
    sx=(np.sum((mask@kg)*mask,axis=1)-mask@np.diag(kg))/(n*(n-1))
    del kg
    # Row center XY over the target, accumulate across disjoint source blocks.
    mxy=np.zeros((x.shape[0],ref['blocks']))
    row_norm=np.zeros(x.shape[0])
    summed=np.zeros((nsets,m))
    batch=ref['batch']
    for i in range(0,x.shape[0],batch_rows):
        j=min(i+batch_rows,x.shape[0])
        cross=gram(x[i:j],y)
        for t in range(ref['blocks']):
            sl=slice(t*batch,(t+1)*batch)
            mxy[i:j,t]=kernel(cross[:,sl],diag[i:j],ref['diag'][sl],bw).mean(1)
        cross-=cross.mean(1,keepdims=True)
        row_norm[i:j]=np.einsum('ij,ij->i',cross,cross)
        summed+=mask[:,i:j]@cross
        del cross
    inner=(mask@row_norm-np.sum(summed**2,axis=1)/n)/((n-1)*(m-1))
    loss=raw+ref['raw']-2*inner
    assert min(loss)>-1e-9
    cov=np.sqrt(np.maximum(loss,0.)/ref['raw'])
    signed_u=(u+ref['u']-2*inner)/ref['u']
    kernel_losses=sx[:,None]+ref['kernels']-2*(mask@mxy)/n
    return dict(mmd=kernel_losses.mean(1),cov=cov,cov_u2=signed_u,
                pred_norm=raw,pred_u=u,inner=inner,
                self_difference=raw-u,kernel_batches=kernel_losses)


def direct_check(backend='numpy'):
    """Dense p by p matrices and all distinct ordered quadruples for a small fixture."""
    gram=Gram(backend)
    rng=np.random.default_rng(26122401)
    x=rng.normal(size=(14,137))
    y=rng.normal(size=(11,137))
    choices=np.array([rng.choice(len(x),n,False) for n in [7,7,7]])
    width=188.
    target=reference(y,width,gram,batch=4,nblocks=2)
    data=statistics(x,y,choices,width,gram,target,batch_rows=5)
    def u4(mat):
        a,b,c,d=np.array(list(itertools.permutations(range(len(mat)),4))).T
        return np.mean(np.einsum('ij,ij->i',mat[a]-mat[b],mat[c]-mat[d])**2)*.25
    def gaussian(a,b):
        return np.exp(-np.sum((a[:,None,:]-b[None,:,:])**2,axis=-1)*(.5/width))
    def off(k):
        return (k.sum()-k.trace())/(len(k)*(len(k)-1))
    s=np.cov(y.T,ddof=1)
    errors=[]
    for no,idx in enumerate(choices):
        z=x[idx]
        t=np.cov(z.T,ddof=1)
        raw=np.linalg.norm(t-s)/np.linalg.norm(s)
        u=(u4(y)+u4(z)-2*np.sum(s*t))/u4(y)
        mmd=np.mean([off(gaussian(b,b))+off(gaussian(z,z))-2*gaussian(z,b).mean() for b in [y[:4],y[4:8]]])
        errors.append(abs(np.array([raw,u,mmd])-[data['cov'][no],data['cov_u2'][no],data['mmd'][no]]))
    err=np.max(errors,axis=0)
    assert err.max()<1e-9,err
    return dict(features=x.shape[1],examples=len(choices),backend=backend,
                max_error_cov=err[0],max_error_u=err[1],max_error_mmd=err[2])


if __name__=='__main__':print(direct_check())
