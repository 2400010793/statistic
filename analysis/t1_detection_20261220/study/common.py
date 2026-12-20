"""Only frozen early arrays may enter candidate construction. No network calls."""
from pathlib import Path
import numpy as np, h5py, hashlib, json, csv, os, sys, time
from scipy.sparse import csr_matrix, csc_matrix
from threadpoolctl import threadpool_limits
SEED=20261122
TRIALS=12
BUDGET=2000
HERE=Path(__file__).resolve().parent
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def savecsv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys()); wr.writeheader();wr.writerows(rows)
def stage(root,s):
    p=root/('p3' if s=='E10.5' else 'raw')/'T1'/(s+'_RNA.h5ad')
    expected={Path(k).name:v for v,k in [line.split() for line in (HERE/'raw_data.sha256').read_text().splitlines()]}
    assert sha(p)==expected[p.name],f'Unexpected file {p}'
    with h5py.File(p,'r') as d:
        x=d['X']; kind=x.attrs['encoding-type']
        cls={'csc_matrix':csc_matrix,'csr_matrix':csr_matrix}[kind]
        y=cls((x['data'][:],x['indices'][:],x['indptr'][:]), shape=tuple(x.attrs['shape'])).tocsr()
        codes=d['obs/celltype/codes'][:]
        assert codes.min()>=0
        labels=d['obs/celltype/categories'].asstr()[:][codes].astype('U')
        genes=d['var/_index'].asstr()[:].astype('U')
        assert len(genes)==len(set(genes))==32285 and y.shape==(len(labels),len(genes))
        assert np.min(y.data)>=0 and np.isfinite(y.data).all()
        return y, labels, genes
def means(x,labels,keys):
    return np.vstack([np.asarray(x[labels==k].sum(axis=0,dtype='f8')).ravel()/int((labels==k).sum()) if (labels==k).any() else np.zeros(x.shape[1]) for k in keys])
def normalized(x):
    x=x.toarray() if hasattr(x,'toarray') else x
    z=np.expm1(x.astype('f8')); return np.log1p(z*(10000/z.sum(1,keepdims=True))).astype('f4')
def project(x,pm,pc):
    return np.vstack([normalized(x[i:i+256])@pc.T-pm@pc.T for i in range(0,x.shape[0],256)])
def assign(z,c):
    return np.square(z[:,None,:]-c[None,:,:]).sum(axis=-1).argmin(axis=1)
def quota(p):
    v=p*BUDGET/p.sum(); q=np.floor(v).astype(int); q[np.argsort(-(v-q),kind='stable')[:BUDGET-q.sum()]]+=1
    assert sum(q)==BUDGET;return q
def rows_q(order,labels,q):
    group=labels[order]; which=[order[group==k][:n] for k,n in enumerate(q)]
    rows=np.concatenate(which)
    assert len(np.unique(rows))==BUDGET
    return rows
def gain(a,b,h):
    return np.clip(1+np.divide(h*(b-a),b,out=np.zeros_like(b),where=b>0),.8,1.2)
def gram(a,b,backend='numpy'):
    if backend=='numpy':return a@b.T
    if backend!='accelerate': raise ValueError(backend)
    import ctypes as ct,ctypes.util
    lib=ct.CDLL(ctypes.util.find_library('Accelerate'))
    fn=lib.cblas_dgemm
    I,D=ct.c_int,ct.c_double
    M=np.ctypeslib.ndpointer('float64',ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
    fn.argtypes=[I,I,I,I,I,I,D,M,I,M,I,D,M,I]
    fn.restype=None
    a=np.ascontiguousarray(a,dtype='f8');b=np.ascontiguousarray(b,dtype='f8')
    assert a.shape[1]==b.shape[1]
    c=np.empty((a.shape[0],b.shape[0]),dtype='f8')
    fn(101,111,112,len(a),len(b),a.shape[1],1.,a,a.shape[1],b,b.shape[1],0.,c,len(b))
    return c
# (key used for selecting rows, update rule, step)
ARMS={'copy':('simple','copy',0.),'labels':('simple','labels',.25),'cluster':('simple','cluster',.25),
      'hybrid':('simple','hybrid',.25),'restricted':('simple','restricted',.25),
      'labels50':('simple','labels',.50),'cluster50':('simple','cluster',.50),'hybrid50':('simple','hybrid',.50),
      'restricted50':('simple','restricted',.50),'k8':('simple','k8',.25),'k16':('simple','k16',.25),
      'fixed8':('simple','fixed8',.25),'refresh9':('simple','refresh9',.25),
      'Q00':('current','copy',0.),'Q01':('current','cluster',.25),
      'Q10':('trend','copy',0.),'Q11':('trend','cluster',.25)}
def prediction(x, idx, model, rule, step):
    # Input rows are sparse E9.5 records. Keep zero pattern and precomputed group gains.
    sparse=x[idx].copy(); v=sparse.data
    if rule=='copy': return sparse
    mask=model['shared'][idx]
    keys=model['labels9'][idx]
    method='cluster' if rule in ('hybrid','labels','restricted') else rule
    cl=model[method+'_g9'][idx]
    a=model[method+'_a']; b=model[method+'_b']
    table=gain(a,b,step)
    # Treat labels with no early match as unchanged.
    if rule in ('labels','hybrid'):
        tablab=gain(model['lt_a'],model['lt_b'],step)
        code=np.where(mask,keys+len(table),cl); table=np.concatenate([table,tablab])
    else: code=cl
    active=mask if rule in ('labels','restricted') else np.ones(len(idx),bool)
    row=np.repeat(np.arange(len(idx)),np.diff(sparse.indptr)); col=sparse.indices
    z=np.expm1(v.astype('f8')*table[code[row],col])
    mult=1e4/np.add.reduceat(z,sparse.indptr[:-1])
    candidate=np.log1p(z*mult[row]).astype('f4')
    v[active[row]]=candidate[active[row]]
    assert np.array_equal(sparse.indptr,x[idx].indptr) and np.isfinite(v).all() and np.array_equal(v>0,x[idx].data>0) and (v>=0).all()
    return sparse

