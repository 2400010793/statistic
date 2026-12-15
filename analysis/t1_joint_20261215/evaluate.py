"""Evaluate projections or all-gene kernels and covariance after early-only freezing."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits
from joint_common import (HERE,EARLY,CLOCK,KEYS,SOURCES,CORE,NTRAIN,POOLS,digest,read,save,
    load_stage,project,edit,csr_digest,daysplit,hash_arrays,forms)
from measure import Gram, reference, statistics, direct_check


def check_freeze(args):
    m=read(args.out/'freeze.json')
    for name,h in m['scripts'].items():assert digest(HERE/name)==h
    for name,path in [('core.py',EARLY),('research.py',CLOCK)]:assert digest(path/name)==m['dependencies'][name]
    for p in (args.panel,args.source):assert digest(p)==m['inputs'][p.name]
    for row,key in zip(m['cases'],KEYS):
        assert row['key']==key and row['private_hash']==digest(args.out/'private'/(key+'.npz'))
    # No target data before this point.
    h=digest(args.target)
    assert h==read(CLOCK/'run_001'/'results.json')['target_hash']
    return m,h


def inputs(args,case,j,x,y):
    k=case['key']
    saved=np.load(args.out/'private'/(k+'.npz'))
    i9=saved['hold']
    assert np.array_equal(i9,daysplit(x.shape[0],9,j)[NTRAIN:])
    assert case['source_hash']==hash_arrays(i9)
    yy=daysplit(y.shape[0],10,j)[NTRAIN:]
    assert len(yy)==12979
    for arm in SOURCES:
        assert hash_arrays(i9[saved[arm]])==case['selection'][arm]['hash']
    return saved,x[i9],y[yy],hash_arrays(yy)


def materialize(x,meta,case,mode):
    pred,en=edit(x,meta['g'],meta['a'],meta['b'],meta['pooled'],mode)
    assert csr_digest(pred)==case['edit'][mode]['hash']
    return pred,en


def panel(args):
    if not __debug__:raise RuntimeError('Assertions required')
    f,h=check_freeze(args)
    gram=Gram(args.backend)
    head=dict(freeze=digest(args.out/'freeze.json'),target_sha=h,
              code={p:digest(HERE/p) for p in ('measure.py','evaluate.py')},
              backend=args.backend,space=args.space)
    path=args.out/'blocks'/args.space
    path.mkdir(exist_ok=True,parents=True)
    audit=direct_check(args.backend)
    if (path/'checks.json').exists():
        assert read(path/'checks.json')['provenance']==head, 'Stale checkpoints. Use a new output folder.'
    else:
        save(path/'checks.json',dict(provenance=head,direct=audit))
    x=load_stage(args.source,args.panel)[0]
    y=load_stage(args.target,args.panel)[0]
    print('Inputs verified.',args.space,flush=True)
    t0=monotonic()
    for j,case in enumerate(f['cases']):
        k=case['key']
        if args.split and args.split!=k:continue
        meta,a,b,idhash=inputs(args,case,j,x,y)
        coords=args.space=='pca'
        def getz(raw):return project(raw,meta['v'],meta['ctr']) if coords else raw
        yt=getz(b)
        bw=case['band' if coords else 'band_full']
        ref=None
        for mode in forms(k):
            output=path/(k+'_'+mode+'.json')
            if output.is_file():
                old=read(output)
                assert old['provenance']==head and old['target_indices']==idhash
                assert old['mode']==mode and old['case']==k
                continue
            if ref is None:
                ref=reference(yt,bw,gram)
                print(k,'target term',round(ref['raw'],5),'time',round(monotonic()-t0,2),flush=True)
            pred,_=materialize(a,meta,case,mode)
            z=getz(pred)
            names=SOURCES if mode in ('raw','step') else CORE
            sel=np.vstack([meta[name] for name in names])
            values=statistics(z,yt,sel,bw,gram,ref)
            arms={}
            for n,name in enumerate(names):
                ids=slice(n*len(POOLS),(n+1)*len(POOLS))
                arms[name]={p:v[ids] for p,v in values.items()}
            result=dict(provenance=head,case=k,mode=mode,band=bw,target_indices=idhash,
                        target_norm=ref['raw'],target_u=ref['u'],target_kernels=ref['kernels'],arms=arms)
            tmp=output.with_suffix('.tmp')
            save(tmp,result)
            tmp.replace(output)
            print(k,mode,'mmd / cov / cov_u2',[(n,*[round(float(arms[n][p].mean()),5)
                for p in ('mmd','cov','cov_u2')]) for n in names],round(monotonic()-t0,1),flush=True)
            del pred,z
        del a,b,yt
    print('Evaluation finished',args.space,round(monotonic()-t0,2),flush=True)


def cli(title):
    p=argparse.ArgumentParser(description=title)
    for flag in ('out','panel','source','target'):p.add_argument('--'+flag,type=Path,required=True)
    return p


if __name__=='__main__':
    p=cli(__doc__)
    p.add_argument('--space',choices=['pca','gene'],required=True)
    p.add_argument('--split',choices=KEYS)
    p.add_argument('--backend',choices=['numpy','accelerate'],default='numpy')
    args=p.parse_args()
    with threadpool_limits(limits=3):
        panel(args)
