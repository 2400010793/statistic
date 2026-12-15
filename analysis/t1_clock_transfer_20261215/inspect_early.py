import sys
from pathlib import Path
import numpy as np
import anndata

for stage in ('8.5','9.5'):
    d=anndata.read_h5ad(Path(sys.argv[1])/('E'+stage+'_RNA.h5ad'))
    x=d.X.tocsr()
    x.eliminate_zeros()
    n=np.diff(x.indptr)
    rows=x.indptr[:-1]
    u=np.expm1(x.data.astype('f8'))
    lo=np.minimum.reduceat(u,rows)
    q=10000/lo
    totals=np.add.reduceat(u,rows)
    idx=np.random.default_rng(912).choice(len(n),400,False)
    err=[];ones=[];mx=[]
    for i in idx:
        y=u[x.indptr[i]:x.indptr[i+1]]/lo[i]
        err.append(np.mean(abs(y-np.rint(y))>.001))
        mx.append(max(abs(y-np.rint(y))))
        ones.append((y<1.0005).sum())
    print(stage,'size',len(n),'n_pos',np.percentile(n,[0,5,25,50,75,95,100]),'sum',totals.min(),totals.max())
    print('q',np.percentile(q,[0,1,5,25,50,75,95,100]),'integer residual',np.percentile(abs(q-np.rint(q)),[50,95,100]),'avg fail',np.mean(err),'max',max(mx),'#units',np.percentile(ones,[0,50,100]))
    print('obs',list(d.obs.keys()),'layers',list(d.layers.keys()),'var',list(d.var.keys()),'raw?',d.raw is not None)
    del x,u,d
