"""Shared operations. Statistical inputs are the challenge log1p(CP10K) matrices."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import anndata

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
STAGES=('E8.5','E9.5','E10.5')
NTRAIN=12000
P=32285
K=12
SEED=20261122
POOLS=list(range(26121601,26121613))
QUALITY=('nonzero','grid_total','entropy','concentration','largest','log_sum')


def save(path,thing):
    def cast(obj):
        if isinstance(obj,np.ndarray):return obj.tolist()
        if isinstance(obj,np.generic):return obj.item()
        raise TypeError(type(obj))
    path.write_text(json.dumps(thing,ensure_ascii=False,indent=2,allow_nan=False,default=cast)+'\n',encoding='utf-8')


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def split(n,stage):
    return np.random.default_rng(26121500+stage).permutation(n)


def load_stage(path,panel):
    f=anndata.read_h5ad(path)
    x=f.X.tocsr()
    ann=f.obs['celltype'].astype(str).to_numpy(dtype='str')
    genes=f.var_names.tolist()
    assert genes==panel.read_text(encoding='utf-8').splitlines() and len(set(genes))==len(genes)==P
    x.eliminate_zeros()
    x.sort_indices()
    assert np.isfinite(x.data).all() and x.data.min()>0
    assert np.all(np.diff(x.indptr)>0) and x.has_canonical_format
    return x,ann


def qc(x):
    n=x.shape[0]
    data=np.empty((n,6),dtype='f8')
    dev=0.
    peak=0.
    nbad=0
    su=0.
    for i in range(0,n,512):
        a=x[i:i+512]
        pos=a.indptr[:-1]
        sizes=np.diff(a.indptr)
        val=a.data.astype('f8')
        v=np.expm1(val)
        total=np.add.reduceat(v,pos)
        su=max(su,abs(total-10000).max())
        unit=np.minimum.reduceat(v,pos)
        grid=10000/unit
        dev=max(dev,float(abs(grid-np.rint(grid)).max()))
        ticks=v/np.repeat(unit,sizes)
        rounded=np.rint(ticks)
        peak=max(peak,float(abs(ticks-rounded).max()))
        nbad+=np.sum(np.add.reduceat(rounded,pos)!=np.rint(grid))
        w=v/np.repeat(total,sizes)
        data[i:i+len(pos)]=np.column_stack([sizes,grid,-np.add.reduceat(w*np.log(w),pos),
            np.add.reduceat(w*w,pos),np.maximum.reduceat(w,pos),np.add.reduceat(val,pos)])
    assert su<.1
    return data,dict(n=n,nnz=x.nnz,density=x.nnz/(n*P),max_total_dev=su,
        grid_distance_to_integer_max=dev,max_ratio_rounding=peak,grid_sum_fail_rows=nbad,
        medians=dict(zip(QUALITY,np.median(data,axis=0))))


def project(x,v,center):
    return (x@v)-center


def classifier(z1,z2):
    data=np.concatenate([z1,z2]).astype('f8')
    ss=StandardScaler().fit(data)
    y=np.r_[np.zeros(len(z1),dtype='i4'),np.ones(len(z2),dtype='i4')]
    model=LogisticRegression(C=.01,solver='lbfgs',tol=1e-8,max_iter=1000)
    model.fit(ss.transform(data),y)
    assert model.n_iter_[0]<1000
    w=model.coef_[0]/ss.scale_
    b=model.intercept_[0]-ss.mean_@w
    np.testing.assert_allclose(data@w+b,model.decision_function(ss.transform(data)),atol=1e-8)
    return np.r_[w,b]


def score(z,beta):return z@beta[:-1]+beta[-1]


def auc(x,y):
    ranks=rankdata(np.r_[x,y],method='average')
    v=(ranks[len(x):].sum()-len(y)*(len(y)+1)*.5)/(len(x)*len(y))
    check=roc_auc_score(np.r_[np.zeros(len(x)),np.ones(len(y))],np.r_[x,y])
    assert abs(check-v)<1e-12
    return v


def bracket(f):
    n=len(f)
    r=rankdata(f,method='average')
    high=2*(r-1)/(n*(n-1))
    low=2*(n-r)/(n*(n-1))
    assert abs(high.sum()-1)<1e-11 and np.allclose((high+low)/2,1/n)
    return np.stack([np.full(n,1/n),high,low])


def select(pairs,f):
    i,j=pairs.transpose(2,0,1)
    return np.where(f[i]>=f[j],i,j), np.where(f[i]>=f[j],j,i)


def mean_x(x):
    return np.asarray(x.sum(axis=0,dtype=np.float64)).ravel()/x.shape[0]


def ker(a,b,bw):
    k=cdist(a,b,'sqeuclidean')
    k*=(-.5/bw)
    np.exp(k,out=k)
    return k


def self_u(k):
    n=len(k)
    return (k.sum()-np.trace(k))/(n*(n-1))
