"""Future-starting prediction sensitivity on E9.5 cells excluded from all five fits."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
import scipy.sparse as sp
import joblib
import anndata as ad
from transport_refinement_core import moving_forecast
from residual_axis_core import decode
from crosslabel_core import cosine

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/moving_shared_round29';OLD=ROOT/'analysis/results/neural_validation_round16'
PLAN={'scope':'Sensitivity of E9.5-starting future forecasts; no E10.5 labels. Reuse five models trained on overlapping cell halves, not independent biological replicates.',
      'probes':'Intersection of all five E9.5 outer checking pools, excluded from every fit and training PCA. Up to32 fixed sorted cells/type. Types with fewer than4 probes reported but not scored for stability.',
      'forecast':'Both fields horizon.5/8steps, then same source-cell positive-support decoder. These source anchors isolate field variation and differ from the candidate legacy neural donor anchor.',
      'measure':'Per-type mean gene change cosine over all10 fit pairs. Compare moving-debiased vs saved original neural models; no tuning.',
      'gates_before_run':{'macro_cosine_change_min':-.02,'worst_type_cosine_change_min':-.05},
      'limit':'Stability alone can reward underprediction and cannot establish future accuracy.'}
(OUT/'sensitivity_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
splits=np.load(ROOT/'analysis/results/validation_round11/split_indices.npz');common=splits['outer0_stage1_check']
for f in range(1,5):common=np.intersect1d(common,splits[f'outer{f}_stage1_check'])
a=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad');X=sp.csr_matrix(a.X);labels=a.obs['celltype'].astype(str).to_numpy();types=joblib.load(OLD/'fold0_neural_flow.joblib')['types'];probes={c:common[labels[common]==c][:32] for c in types};changes={};audit=[]
for f in range(5):
    model=joblib.load(OLD/f'fold{f}_neural_flow.joblib');heads=joblib.load(OUT/f'fold{f}_heads.joblib');V=model['pca_components']
    for k,c in enumerate(types):
        ix=probes[c]
        if len(ix)<4:continue
        source=X[ix].toarray();origin=source@V.T;pos=origin.copy();onehot=np.zeros((len(ix),len(types)));onehot[:,k]=1
        for step in range(8):
            features=np.concatenate([(pos-model['center'])/model['scale'],onehot],axis=1).astype(np.float32);vel=model['network'].predict(features)*model['scale'];vel*=np.minimum(1,model['caps'][c]/np.maximum(np.linalg.norm(vel,axis=1),1e-12))[:,None];pos+=.5/8*vel
        goal,_=moving_forecast(origin,heads[c]['moving_debiased'],horizon=.5,steps=8)
        for m,target in [('original',pos),('moving_debiased',goal)]:
            pred=source.copy();convsum=0
            for j in range(len(ix)):pred[j],conv,accepted,niter=decode(source[j],target[j],V);convsum+=conv
            changes[f'{f}_{c}_{m}']=(pred.astype(float)-source).mean(0);audit.append({'fold':f,'type':c,'method':m,'n_probe':len(ix),'converged':int(convsum)})
    print(json.dumps({'fold':f,'probe_count':sum(len(p) for p in probes.values() if len(p)>=4)}),flush=True)
rows=[]
for c in types:
    if len(probes[c])<4:rows.append({'celltype':c,'n_probe':len(probes[c]),'evaluated':False});continue
    scores={m:float(np.mean([cosine(changes[f'{i}_{c}_{m}'],changes[f'{j}_{c}_{m}']) for i,j in itertools.combinations(range(5),2)])) for m in ['original','moving_debiased']}
    rows.append({'celltype':c,'n_probe':len(probes[c]),'evaluated':True,**scores,'change':scores['moving_debiased']-scores['original'],'mean_motion_norms':{m:[float(np.linalg.norm(changes[f'{i}_{c}_{m}'])) for i in range(5)] for m in scores}})
tested=[r for r in rows if r['evaluated']];macro=float(np.mean([r['change'] for r in tested]));worst=min(r['change'] for r in tested);gates={'macro':macro>=-.02,'worst_type':worst>=-.05}
np.savez_compressed(OUT/'sensitivity_means.npz',**changes);np.savez_compressed(OUT/'sensitivity_probes.npz',**probes)
report={**PLAN,'rows':rows,'audit':audit,'common_probe_pool':len(common),'macro_change':macro,'worst_type_change':worst,'gates':gates,'gate_passed':all(gates.values()),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'sensitivity_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'gates':gates,'macro':macro,'worst':worst,'rows':rows}),flush=True)
