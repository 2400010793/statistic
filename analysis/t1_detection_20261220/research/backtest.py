"""Retrospective T1 panel, E9.5 to E10.5. No network, no uploads, no new model fits to the outcome.
Usage: python research/backtest.py --data DATA --run EARLY_RUN --out NEW_DIR
Use python research/summary.py NEW_DIR after the evaluation completes.
"""
from pathlib import Path
import argparse, os, sys, time, json, csv, hashlib, platform, importlib.metadata as md
from unittest.mock import patch
BASE=Path(__file__).resolve().parents[1]
THIS=BASE/'research'
sys.path[:0]=[str(BASE/'study'),str(BASE/'vendor')]
from common import sha, stage, prediction, ARMS, savecsv, write, TRIALS, BUDGET, threadpool_limits
from evaluate import verify
import core_metrics as kit
import scipy.stats as stats
import sklearn.decomposition as dec
import numpy as np

KIT_SHA='3be7099a0c9a7ad5b609f86078871ed8290ed0bd8916b0cb3e14fb9831909f31'
PANEL=json.loads((THIS/'T1-val.json').read_text())
ANCH=PANEL['anchors']
WEIGHT={'des':.25,'dcs':.25,'mmd':.30,'css':.20}
NM=dict(zip(WEIGHT, ('de_score','de_direction','mmd_u','variogram')))
PRIMARY=['copy','labels','cluster','hybrid']
def idhash(v):
    return hashlib.sha256(np.asarray(v,dtype='<i8').tobytes()).hexdigest()[:16]
def dense(A):
    return np.ascontiguousarray(A.toarray(),dtype=np.float32)
def chunk_de(y,r,block=512):
    # The Mann-Whitney calculation is per gene. BH still sees ALL 32,285 p-values together.
    test=stats.mannwhitneyu
    def tiled(a,b,axis,alternative):
        assert axis==0 and alternative=='two-sided' and a.shape[1]==b.shape[1]
        values=[test(a[:,i:i+block],b[:,i:i+block],axis=0,alternative='two-sided')
                for i in range(0,a.shape[1],block)]
        return tuple(np.concatenate(c) for c in zip(*values))
    with patch.object(stats,'mannwhitneyu',tiled):
        return kit.de_genes(y,r)
def check_de(y,r):
    # Direct comparison for a fixed subset of real columns in exactly the same row order.
    cols=np.arange(0,y.shape[1],13)
    a,b=np.ascontiguousarray(y[:,cols]),np.ascontiguousarray(r[:,cols])
    v=kit.de_genes(a,b)
    u=chunk_de(a,b,block=233)
    for x,z in zip(u,v):np.testing.assert_array_equal(x,z)
    return dict(n_genes=len(cols),up=len(u[0]),down=len(u[1]),matches=True)
def build_draw(x,y,d):
    iref=np.random.default_rng(2026121960+d).choice(x.shape[0],PANEL['ref_cells'],replace=False)
    I=np.random.default_rng(2026121980+d).choice(y.shape[0],2*PANEL['truth_cells'],replace=False)
    h,t=kit.split_half(len(I),seed=2026122000+d)
    assert len(set(I[h]) & set(I[t]))==0 and len(h)==len(t)==1249
    return iref,I[h],I[t]
def getpred(x,m,f,arm,truth,old):
    pool,rule,step=ARMS[arm];ix=m[pool][f]
    assert len(np.unique(ix))==len(ix)==BUDGET
    z=prediction(x,ix,m,rule,step); v=dense(z)
    assert np.isfinite(v).all() and v.min()>=0 and v.shape==(BUDGET,PANEL['n_genes'])
    rmse=float(np.sqrt(np.mean((v.mean(0,dtype='f8')-truth)**2)))
    assert abs(rmse-float(old[f+1,arm]['rmse']))<1e-10,(f,arm,rmse,old[f+1,arm]['rmse'])
    return v,ix,rmse
def score(p,y,r,de,pc):
    def precomputed(a,b,alpha,min_lfc):
        assert a is y and b is r and alpha==.05 and min_lfc==.25
        return de
    class FixedPCA:
        def __init__(self,n_components,random_state):
            assert n_components==pc.n_components==30 and random_state==pc.random_state==0
        def fit(self,a):
            assert a is y
            return pc
    with patch.object(kit,'de_genes',precomputed):
        status=kit.de_score(p,y,r)
    with patch.object(dec,'PCA',FixedPCA):
        dist=kit.mmd_unbiased(p,y,seed=0)
    raw=dict(des=status['score'],dcs=kit.de_direction(p,y,r),mmd=dist,css=kit.variogram_score(p,y,seed=0))
    skill={k+'_skill':(100*kit.skill(v,**ANCH[NM[k]],lower_is_better=(k in ('mmd','css'))) if np.isfinite(v) else 0.) for k,v in raw.items()}
    total=sum(w*skill[k+'_skill'] for k,w in WEIGHT.items())
    result=dict(**raw,**skill,local_score=total,des_hits=round(status['raw']*status['n_true']) if np.isfinite(status['raw']) else None,
                des_raw=status['raw'],des_null=status['chance'],n_up=status['n_up'],n_down=status['n_dn'])
    return result
def run(args):
    data,run,out=args.data,args.run,args.out
    assert not (sys.flags.optimize or TRIALS!=12)
    assert sha(kit.__file__)==KIT_SHA and sha(THIS/'protocol_v2.md')==(THIS/'protocol_v2.sha256').read_text().split()[0]
    verify(run)
    assert PANEL['key']=='T1:val' and PANEL['ref_cells']==1706 and PANEL['truth_cells']==1249
    out.mkdir(parents=True,exist_ok=False)
    with (run/'paired.csv').open(encoding='utf-8-sig') as f:
        old={(int(row['trial']),row['arm']):row for row in csv.DictReader(f)}
    assert len(old)==TRIALS*len(ARMS)
    model=dict(np.load(run/'early.npz',allow_pickle=False))
    x,t,g=stage(data,'E9.5')
    assert np.array_equal(model['genes'],g) and np.array_equal(np.unique(t,return_inverse=True)[1],model['labels9'])
    assert hashlib.sha256('\n'.join(g).encode()).hexdigest()[:16]==PANEL['genes_sha256']
    y,_,gg=stage(data,'E10.5'); assert np.array_equal(g,gg) and (x.shape[0],y.shape[0])==(17057,24979)
    truth=np.asarray(y.sum(axis=0,dtype=np.float64)).ravel()/y.shape[0]
    evidence=dict(python=platform.python_version(),platform=platform.system()+' '+platform.machine(),
            packages={k:md.version(k) for k in ['scipy','scikit-learn','numpy','h5py','threadpoolctl']},
            freeze_sha256=sha(run/'freeze.json'),paired_sha256=sha(run/'paired.csv'),kit_sha256=sha(kit.__file__),
            protocol_sha256=sha(THIS/'protocol_v2.md'),scorer_sha256=sha(__file__),panel_sha256=sha(THIS/'T1-val.json'),
            default_seed=0,primary=PRIMARY,weights=WEIGHT,anchors=ANCH,flags='Paired E10.5 local resamples only. Not a new submission.')
    rows=[];draws=[];cache={};tick=time.time()
    for phase in ('primary','auxiliary','cross'):
        for d in range(TRIALS):
            iref,I,J=build_draw(x,y,d)
            r=dense(x[iref]);a=dense(y[I])
            if phase=='primary':
                if d==0:evidence['de_check']=check_de(a,r)
                de=chunk_de(a,r)
                pc=dec.PCA(n_components=30,random_state=0).fit(a)
                cache[d]=(de,pc)
                draws.append(dict(draw=d+1,ref_seed=2026121960+d,sample_seed=2026121980+d,split_seed=2026122000+d,
                                  ref=len(iref),truth=len(I),unused=len(J),ref_hash=idhash(iref),target_hash=idhash(I),
                                  unused_hash=idhash(J),n_up=len(de[0]),n_down=len(de[1])))
                savecsv(out/'draws.csv',draws)
            de,pc=cache[d]
            if phase=='primary':pairs=[(d,k) for k in PRIMARY]
            if phase=='auxiliary':pairs=[(d,k) for k in ARMS if k not in PRIMARY]
            if phase=='cross':pairs=[(f,k) for f in range(TRIALS) if f!=d for k in PRIMARY]
            for f,k in pairs:
                p,ix,rmse=getpred(x,model,f,k,truth,old)
                info=score(p,a,r,de,pc)
                if not rows:
                    # Redo all but the high-memory U test using the direct functions on the first full-size pair.
                    direct={'mmd':kit.mmd_unbiased(p,a,seed=0),'css':kit.variogram_score(p,a,seed=0),'dcs':kit.de_direction(p,a,r)}
                    test=stats.mannwhitneyu
                    def tiled(u,v,axis,alternative):
                        vals=[test(u[:,s:s+1024],v[:,s:s+1024],axis=axis,alternative=alternative)
                              for s in range(0,u.shape[1],1024)]
                        return tuple(np.concatenate(z) for z in zip(*vals))
                    with patch.object(stats,'mannwhitneyu',tiled):direct['des']=kit.de_score(p,a,r)['score']
                    evidence['uncached_abs_difference']={k:float(abs(v-info[k])) for k,v in direct.items()}
                    assert max(evidence['uncached_abs_difference'].values())<1e-7
                    write(out/'audit_v2.json',evidence)
                rows.append(dict(phase=phase,trial=f+1,draw=d+1,arm=k,n=len(ix),source_hash=idhash(ix),
                                 overlap_ref=int(np.intersect1d(ix,iref).size),rmse=rmse,**info))
                if phase=='primary':print(f+1,k,*(round(info[k],7) for k in [*WEIGHT,'local_score']),flush=True)
                del p
            savecsv(out/'progress.csv',rows)
            print(phase,d+1,len(rows),'rows',round(time.time()-tick,1),'s',flush=True)
            del r,a
    assert len(rows)==12*17+12*11*4==len({(r['trial'],r['draw'],r['arm']) for r in rows})
    verify(run)
    evidence.update(n_rows=len(rows),valid_raw={k:int(sum(np.isfinite(row[k]) for row in rows)) for k in WEIGHT},
                    all_rmse_rechecked=True)
    (out/'progress.csv').rename(out/'backtest.csv')
    write(out/'audit_v2.json',evidence)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('data','run','out'):ap.add_argument('--'+key,type=Path,required=True)
    with threadpool_limits(limits=2):run(ap.parse_args())

