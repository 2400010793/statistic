"""Fit, construct and fingerprint candidate predictions without a target path."""
import argparse
import sys
from pathlib import Path
import numpy as np
from importlib.metadata import version
from scipy.spatial.distance import pdist,cdist
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from research import (HERE,SEED,POOLS,K,NTRAIN,STAGES,load_stage,split,project,qc,save,digest,
                      classifier,score,select,bracket,auc,mean_x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--early',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    private=out/'private'
    private.mkdir()
    inputs={args.panel.name:digest(args.panel)}
    early=[]
    annotations=[]
    quality=[]
    profiles={}
    paths=[args.early/(s+'_RNA.h5ad') for s in STAGES[:2]]
    for t,path in enumerate(paths,8):
        inputs[path.name]=digest(path)
        x,a=load_stage(path,args.panel)
        q,desc=qc(x)
        assert desc['grid_sum_fail_rows']==0 and desc['max_ratio_rounding']<.01
        profiles[STAGES[t-8]]=desc
        early.append(x)
        annotations.append(a)
        quality.append(q)
        print('Loaded',path.name,x.shape,'grid check',desc['grid_sum_fail_rows'],flush=True)
    ii=[split(x.shape[0],j) for j,x in enumerate(early,8)]
    train=np.vstack([x[i[:1500]].toarray() for x,i in zip(early,ii)]).astype('f8')
    pca=PCA(20,svd_solver='randomized',random_state=SEED).fit(train)
    v=np.ascontiguousarray(pca.components_.T)
    center=pca.mean_@v
    space=train@v-center
    km=KMeans(K,n_init=10,random_state=SEED).fit(space)
    z=[project(x,v,center) for x in early]
    groups=[km.predict(e) for e in z]
    for i,g in enumerate(groups):
        assert np.array_equal(g,cdist(z[i],km.cluster_centers_,'sqeuclidean').argmin(1))
    feat=dict(gene=z,profile=quality)
    models={}
    scores={}
    aucs={}
    for name,values in feat.items():
        beta=classifier(*[f[ids[:NTRAIN]] for f,ids in zip(values,ii)])
        models[name]=beta
        scores[name]=[score(f[ids[NTRAIN:]],beta) for f,ids in zip(values,ii)]
        aucs[name]=auc(*scores[name])
    band=float(np.median(pdist(z[1][ii[1][:1000]],'sqeuclidean')))
    n=len(ii[1])-NTRAIN
    pairs=np.stack([np.random.default_rng(seed).permutation(n)[:4000].reshape(2000,2) for seed in POOLS])
    high,low=select(pairs,scores['gene'][1])
    qhigh,_=select(pairs,scores['profile'][1])
    pools={'random':pairs[:,:,0],'random_b':pairs[:,:,1],'later':high,'earlier':low,'profile_later':qhigh}
    for i in range(len(POOLS)):
        assert np.array_equal(np.sort(pairs[i].ravel()),np.sort(np.r_[high[i],low[i]]))
        for ids in pools.values():assert len(np.unique(ids[i]))==2000
    np.savez_compressed(out/'design.npz',idx8=ii[0],idx9=ii[1],pairs=pairs,**pools)
    np.savez(private/'fit.npz',pca=v,center=center,centroids=km.cluster_centers_,
        coef=models['gene'],qcoef=models['profile'],z8=z[0],z9=z[1],g8=groups[0],g9=groups[1],
        q8=quality[0],q9=quality[1],s8=scores['gene'][0],s9=scores['gene'][1],
        c8=scores['profile'][0],c9=scores['profile'][1],w=bracket(scores['gene'][1]),
        a8=annotations[0],a9=annotations[1])
    f=dict(inputs=inputs,versions={x:version(x) for x in ('anndata','numpy','scipy','scikit-learn','threadpoolctl','pandas','h5py')},
        python=sys.version.split()[0],profiles=profiles,train_per_stage=NTRAIN,fit_seed=SEED,pool_seeds=POOLS,
        basis_variance=pca.explained_variance_ratio_.sum(),bandwidth_sq=band,
        train_test_disjoint=all(np.intersect1d(k[:NTRAIN],k[NTRAIN:]).size==0 for k in ii),
        early_auc=aucs,arms=list(pools),
        code={s:digest(HERE/s) for s in ['protocol.md','initial_notes.md','fit.py','research.py']},
        frozen={s:digest(out/s) for s in ['design.npz','private/fit.npz']})
    assert f['train_test_disjoint'] and all(digest(p)==inputs[p.name] for p in paths)
    save(out/'freeze.json',f)
    print('Frozen before scoring.',aucs,'sigma squared',band,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
