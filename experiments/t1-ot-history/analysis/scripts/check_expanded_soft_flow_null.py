"""Three same-stage velocity-module controls; not a full pipeline null."""
from pathlib import Path
import json,time
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
from soft_pair_flow_core import coupling,fit_flow,predict_flow
from residual_axis_core import decode
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'analysis/results';OUT=R/'expanded_soft_flow_round45'
PLAN={'scope':'Velocity-module negative controls only. Three disjoint E9.5 reference-half draws; common excluded E9.5 probes. No full type-axis/population correction, because their null refitting would confound the velocity comparison.',
      'representation':'Fixed fold0 Q50 representation; OT matching computed in original PCA20 just as in the real-stage experiment. Probe cells excluded. Refit center/scale on E9.5 training cells; both arms use same observed50D barycentric velocity caps.',
      'training':'Each type has up to128 cells per reference half, same128 limit for both arms; exact OT then identical120-epoch protocol. Counts below128 are kept, not excluded. Fixed derived-label validation anchors.',
      'prediction':'Half-step flow on up to32 checking cells/type, raw query-cell expression as common decoder anchor. Report latent and full-expression false motion. No stage labels or future measurements used.',
      'gate':'Average over three replicates of the ratio of type-macro mean full-gene motion (soft/bary) <=1.10. Report absolute motion and every type; passing does not prove zero false motion or future accuracy.'}
(OUT/'null_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
a=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad');X=sp.csr_matrix(a.X);labels=a.obs['celltype'].astype(str).to_numpy();del a
original=joblib.load(R/'expanded_soft_flow_round45/fold0_matched_barycentric.joblib');V=original['pca_components'];Z=np.asarray(X@V.T)
matching_V=joblib.load(R/'neural_validation_round16/fold0_neural_flow.joblib')['pca_components'];matching_Z=np.asarray(X@matching_V.T)
split=np.load(R/'validation_round11/split_indices.npz');train=split['outer0_stage1_train'];check=split['outer0_stage1_check']
template={k:original[k] for k in ['caps','types','pca_components']};template.update(center=Z[train].mean(0),scale=np.maximum(Z[train].std(0),.1))
probe_rng=np.random.default_rng(2026112500);probes={c:np.sort(probe_rng.choice(check[labels[check]==c],min(32,sum(labels[check]==c)),replace=False)) for c in original['types']}
allrows=[];fits=[]
for rep in range(3):
    cached=OUT/f'null{rep}_results.json'
    if cached.exists():allrows.extend(json.loads(cached.read_text())['rows']);continue
    start=time.monotonic();rng=np.random.default_rng(2026112501+rep);pairs={}
    for c in original['types']:
        left,right=np.array_split(rng.permutation(train[labels[train]==c]),2)
        ei=np.sort(rng.choice(left,min(128,len(left)),replace=False));li=np.sort(rng.choice(right,min(128,len(right)),replace=False))
        assert not len(np.intersect1d(ei,li)) and not len(np.intersect1d(np.concatenate([ei,li]),probes[c]))
        p=coupling(matching_Z[ei],matching_Z[li]);p['E']=Z[ei];p['L']=Z[li];p['ancestor']=p['conditional'].T@p['E'];valid=np.zeros(len(li),bool);valid[rng.choice(len(li),max(1,len(li)//5),replace=False)]=True
        p.update(validation_anchor=valid,early_indices=ei,late_indices=li);pairs[c]=p
    joblib.dump(pairs,OUT/f'null{rep}_couplings.joblib',compress=3);rows=[]
    for m in ['matched_barycentric','soft_pairs']:
        model,history=fit_flow(template,pairs,m,2026112600+rep,lambda d:print(json.dumps({'null_rep':rep,**d}),flush=True))
        joblib.dump(model,OUT/f'null{rep}_{m}.joblib',compress=3);fits.append({'rep':rep,**history})
        for c,ix in probes.items():
            query=X[ix].toarray();origin=Z[ix];goal=predict_flow(model,origin,c,horizon=.5)
            pred=np.stack([decode(a,t,V)[0] for a,t in zip(query,goal)])
            assert np.isfinite(pred).all() and np.array_equal(pred>0,query>0) and np.allclose(np.expm1(pred.astype(float)).sum(1),10000,rtol=1e-6)
            rows.append({'rep':rep,'method':m,'type':c,'n_probes':len(ix),'latent_false_motion':float(np.linalg.norm(goal-origin,axis=1).mean()),
                         'gene_false_motion':float(np.linalg.norm(pred.astype(float)-query,axis=1).mean()),'n_early':len(pairs[c]['E']),'n_late':len(pairs[c]['L'])})
    allrows.extend(rows);report={'rep':rep,'rows':rows,'elapsed':time.monotonic()-start,'fits':[f for f in fits if f['rep']==rep]}
    cached.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'null_rep':rep,'elapsed':report['elapsed']}),flush=True)
ratios=[]
for rep in range(3):
    means={m:float(np.mean([r['gene_false_motion'] for r in allrows if r['rep']==rep and r['method']==m])) for m in ['matched_barycentric','soft_pairs']}
    ratios.append({'rep':rep,'gene_motion':means,'ratio':means['soft_pairs']/max(means['matched_barycentric'],1e-12)})
report={'plan':PLAN,'rows':allrows,'replicates':ratios,'average_ratio':float(np.mean([r['ratio'] for r in ratios]))}
report['passed']=report['average_ratio']<=1.10
(OUT/'null_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'replicates':ratios,'passed':report['passed']}),flush=True)
