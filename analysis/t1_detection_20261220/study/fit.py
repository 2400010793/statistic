"""Stage 1. No E10.5 file is opened. Write early model, row indices and signatures in a new directory."""
from common import *
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import argparse
def main(data,out,backend):
    out.mkdir(parents=True,exist_ok=False)
    assert sha(HERE/'protocol.md')==(HERE/'protocol.sha256').read_text().split()[0]
    x8,t8,genes=stage(data,'E8.5');x9,t9,g=stage(data,'E9.5')
    assert np.array_equal(g,genes)
    keys,code=np.unique(t9,return_inverse=True); shared=np.isin(t9,np.unique(t8))
    model=dict(genes=genes,lt_a=means(x8,t8,keys),lt_b=means(x9,t9,keys),labels9=code,shared=shared)
    rng=np.random.default_rng(SEED)
    sample=np.vstack([x[rng.choice(x.shape[0],1500,replace=False)].toarray() for x in (x8,x9)])
    raw=sample.astype('f8'); K=gram(raw,raw,backend); diag=np.diag(K)
    d2=diag[:,None]+diag[None,:]-2*K
    bw=float(np.median(d2[np.triu_indices(len(raw),k=1)])); del K,diag,d2,raw
    model['bandwidth2']=bw
    train=normalized(sample);del sample
    pca=PCA(20,svd_solver='randomized', random_state=SEED).fit(train)
    model['pm']=pca.mean_;model['pc']=pca.components_
    z8=project(x8,pca.mean_,pca.components_);z9=project(x9,pca.mean_,pca.components_)
    z=pca.transform(train)
    def fit(k,z):return KMeans(k,n_init=10,random_state=SEED).fit(z).cluster_centers_
    centers={'cluster':fit(12,z),'k8':fit(8,z),'k16':fit(16,z),'fixed8':fit(12,z[:1500])}
    before=assign(z9,centers['fixed8'])
    centers['refresh9']=np.array([z9[before==k].mean(axis=0) if any(before==k) else centers['fixed8'][k] for k in range(12)])
    report={'n8':len(t8),'n9':len(t9),'n_shared9':int(shared.sum()),'bandwidth2':bw,'seeds':[2026121900+i for i in range(TRIALS)],'groups':{}}
    for name,c in centers.items():
        ga=assign(z8,c);gb=assign(z9,c)
        na=np.bincount(ga,minlength=len(c));nb=np.bincount(gb,minlength=len(c))
        assert min(na)>0 and min(nb)>0
        model.update({name+'_centers':c,name+'_g8':ga,name+'_g9':gb,
                      name+'_a':means(x8,ga,range(len(c))),name+'_b':means(x9,gb,range(len(c)))})
        report['groups'][name]=dict(n8=na.tolist(),n9=nb.tolist())
        print(name,na,nb,flush=True)
    q=model['cluster_g9']; p8=np.bincount(model['cluster_g8'])/len(t8);p9=np.bincount(q)/len(t9)
    ratio=p9*(p9/p8)**.25
    report['p8']=p8.tolist();report['p9']=p9.tolist()
    for samplekey,pr in [('current',p9),('trend',ratio)]:
        n=quota(pr);report[samplekey+'_quotas']=n.tolist()
        model[samplekey]=np.array([rows_q(np.random.default_rng(seed).permutation(len(q)),q,n) for seed in report['seeds']])
    model['simple']=np.array([np.random.default_rng(seed).permutation(len(q))[:BUDGET] for seed in report['seeds']])
    report['refresh_fraction9']=float(np.mean(before!=model['refresh9_g9']))
    report['arms']=ARMS
    np.savez(out/'early.npz',**model)
    write(out/'design.json',report)
    write(out/'freeze.json',{str(p.name):sha(p) for p in [out/'early.npz',out/'design.json',HERE/'protocol.md',HERE/'fit.py',HERE/'common.py',HERE/'raw_data.sha256']})
    print('Frozen. E10.5 not read.',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('data',type=Path);a.add_argument('run',type=Path);a.add_argument('--backend',default='numpy',choices=['numpy','accelerate']);args=a.parse_args()
    with threadpool_limits(limits=2):main(args.data,args.run,args.backend)

