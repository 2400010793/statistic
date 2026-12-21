"""Independent scoring on the first split for the new 2-alpha candidate."""
from fit_ext import load,P
import numpy as np, csv,json
from threadpoolctl import threadpool_limits
import core_metrics as kit
def main():
    par=np.load(P/'frozen/fit.npz')
    ids=par['rows'][0,0]
    x=load('E16.5')[ids].toarray()
    old=par['b']; current=par['c'];groups=par['group'][ids]
    # Rebuild from the ratio and the observed rows, independent of correct_cells().
    z=x.copy()
    for k in range(len(current)):
        s=par['steps'][k]*2
        if s==0:continue
        ix=groups==k
        valid=current[k]>0
        scale=np.ones(len(valid))
        scale[valid]+=s*(1-old[k,valid]/current[k,valid])
        intensity=np.expm1(x[ix].astype('f8')*np.clip(scale,.8,1.2))
        z[ix]=np.log1p(intensity*1e4/intensity.sum(1,keepdims=True))
    y=load('E18.5')
    i,j=np.split(np.random.default_rng(2026124200).permutation(y.shape[0]),2)
    target=y[i].toarray()
    oldrow=next(q for q in csv.DictReader((P/'draws/01.csv').open(encoding='utf-8-sig'))if q['method']=='twice')
    raw=[kit.de_score(z,target,x)['score'],kit.de_direction(z,target,x),kit.mmd_unbiased(z,target),kit.variogram_score(z,target)]
    saved=np.array([float(oldrow[k])for k in ('des','dcs','mmd','css')])
    out={'draw':1,'method':'twice','direct':list(map(float,raw)),'stored':saved.tolist(),'max_abs_diff':float(np.max(np.abs(raw-saved)))}
    print(out,flush=True)
    np.testing.assert_allclose(raw,saved,atol=1e-7,rtol=0)
    (P/'spot_check.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
