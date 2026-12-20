"""Change velocity supervision only; replay the complete scored-best pipeline."""
from pathlib import Path
import json,hashlib,time
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
from temporal_soft_pair_flow_core import coupling,fit_flow,predict_flow
from residual_axis_core import decode
from protected_residual_decoder import protected_decode
from validate_population_state_residual import evaluate
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'analysis/results';OUT=R/'temporal_soft_flow_round44';OUT.mkdir(exist_ok=True)
PLAN={'scope':'Five reused historical population folds. No E10.5 truth, no API or external measured data.',
      'question':'Round43 soft autonomous supervision roughly doubled pooled MMD in initial folds. Does explicit interpolation time recover endpoint distribution accuracy? Same reused partitions; this is an exploratory follow-up.',
      'arms':['cached original scored-best design','matched_barycentric: same new resampling/MLP training protocol but averaged ancestors','soft_pairs: conditional OT-weighted early anchors sampled for every late anchor and interpolation point'],
      'fixed':'PCA20, scaling, anchor cell IDs, OT epsilon=.1 median cost, old per-type velocity caps,64x64 tanh, Adam,L2=.001,batch256,max120 epochs,20-epoch patience. Both new arms resample4 points/late anchor/epoch and use a fixed16-point training-derived validation set. Same initialization and interpolation random streams.',
      'generation':'Same1024 source,1536 target cells and original donors/precorrected expression anchors. Only replace velocity targets; then use the same bounded decoder, frozen expanded50 per-type correction, and the SAME learned population-axis correction rule (half the still-missing projected shift). Early-only types keep their previous baseline before the same population correction.',
      'representation':'Both matched barycentric and soft-pair arms append2*t-1 as an input. Backtest integrates t0->1. Future continuation, if qualified, freezes time at1 while integrating from E9.5 for horizon0.5. This is an extrapolation assumption. Still no bidirectional refinement, learned VAE or dynamic regularization; not full scFM.',
      'gates':'Against BOTH the scored-best local replay and matched barycentric control: average pooled MMD improves>=5%, at least4/5 MMD fold wins, DE loss<=.005, direction loss<=.005, variogram and meanRMSE <=1.01x. Same-stage ENDPOINT-continuation added-motion ratio soft/bary <=1.10 averaged over3 controls; backtest interpolation motion separately reported. Failed gates mean no submission recommendation.',
      'limits':['Couplings are statistical assignments, not observed ancestry.','Both endpoints constrain interpolation but do not identify future continuation.','Fixed caps and donors may limit a new velocity field; report rather than silently change them.','Repeated cell partitions are not independent embryos.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
(OUT/'source_notes.json').write_text(json.dumps({'paper':'https://arxiv.org/abs/2605.22340','use':'Method inspiration: soft coupling targets. Independent simplified implementation; no paper measurements, pretrained weights or code imported.','not_implemented':['bidirectional coupling refinement','learned latent encoder','distribution-level dynamic regularization']},indent=2)+'\n')
data=[ad.read_h5ad(ROOT/f'data/raw/T1/{s}_RNA.h5ad') for s in ['E8.5','E9.5']];X=[sp.csr_matrix(a.X) for a in data];labels=[a.obs['celltype'].astype(str).to_numpy() for a in data];del data
split=np.load(R/'validation_round11/split_indices.npz')
for fold in range(5):
    if (OUT/f'fold{fold}_results.json').exists():continue
    begin=time.monotonic();template=joblib.load(R/f'neural_validation_round16/fold{fold}_neural_flow.joblib');V=template['pca_components']
    Z=[np.asarray(x@V.T) for x in X];train=[split[f'outer{fold}_stage{s}_train'] for s in range(2)];pairs={};coupling_audit=[]
    for c in template['types']:
        original=template['pairs'][c];ei=original['early_indices'];li=original['late_indices']
        assert np.isin(ei,train[0]).all() and np.isin(li,train[1]).all()
        p=coupling(Z[0][ei],Z[1][li]);p['validation_anchor']=original['validation_anchor'];p['early_indices']=ei;p['late_indices']=li;pairs[c]=p
        err=float(np.max(abs(p['ancestor']-original['ancestor'])));assert err<1e-8
        vm=float(np.sum(np.var(p['E'],axis=0)));va=float(np.sum(np.var(p['ancestor'],axis=0)))
        coupling_audit.append({'type':c,'original_ancestor_replay_error':err,'marginal_error':p['marginal_error'],'source_barycentric_variance_ratio':va/vm})
    joblib.dump(pairs,OUT/f'fold{fold}_couplings.joblib',compress=3)
    models={};fit_audit={}
    for m in ['matched_barycentric','soft_pairs']:
        dest=OUT/f'fold{fold}_{m}.joblib'
        if dest.exists():models[m]=joblib.load(dest);fit_audit[m]=json.loads((OUT/f'fold{fold}_{m}_fit.json').read_text())
        else:
            models[m],fit_audit[m]=fit_flow(template,pairs,m,2026112300+fold,lambda d:print(json.dumps({'fold':fold,**d}),flush=True))
            joblib.dump(models[m],dest,compress=3);(OUT/f'fold{fold}_{m}_fit.json').write_text(json.dumps(fit_audit[m],indent=2)+'\n')
    saved=np.load(R/f'population_state_round38/fold{fold}_predictions.npz');src=saved['source_indices'];tgt=saved['target_indices'];donors=saved['donor_indices'];ref=X[0][src].toarray();truth=X[1][tgt].toarray()
    assert not len(np.intersect1d(src,train[0])) and not len(np.intersect1d(tgt,train[1]))
    Q=joblib.load(R/f'expanded_protection_round36/fold{fold}_protection.joblib')['basis'];axes=joblib.load(R/f'expanded_protection_round36/fold{fold}_heads.joblib')
    output={m:ref.copy() for m in models};replay=ref.copy();old_expanded=ref.copy();audit=[];latent={m:Z[0][src].copy() for m in models}
    for c in template['types']:
        ix=np.flatnonzero(labels[0][src]==c);origin=Z[0][src[ix]];old_goal=predict_flow(template,origin,c)
        raw=X[0][donors[ix]].toarray();residual=(old_goal-Z[0][donors[ix]])@V;gain=np.exp(np.clip(.5*residual/(raw+.25),-np.log(2),np.log(2)))
        anchor=(raw*gain).astype(float);counts=np.expm1(anchor);counts*=10000/counts.sum(1,keepdims=True);anchor=np.log1p(counts).astype(np.float32)
        old_base=np.stack([decode(a,t,V)[0] for a,t in zip(anchor,old_goal)]);replay[ix]=old_base
        axis=axes[c];extra=ref[ix]@axis['axis']+axis['length']
        old_expanded[ix]=np.stack([protected_decode(b,Q,axis['axis'],t)[0] for b,t in zip(old_base,extra)])
        for m,model in models.items():
            goal=predict_flow(model,origin,c);latent[m][ix]=goal
            base=np.stack([decode(a,t,V)[0] for a,t in zip(anchor,goal)])
            results=[protected_decode(b,Q,axis['axis'],t) for b,t in zip(base,extra)];output[m][ix]=np.stack([p for p,d in results])
            audit.append({'type':c,'method':m,'cells':len(ix),'accepted_axis':sum(d['accepted'] for p,d in results),'latent_mean_change':float(np.linalg.norm((goal-origin).mean(0)))})
    err0=float(np.max(abs(replay-saved['original'])));err1=float(np.max(abs(old_expanded-saved['expanded50'])))
    assert err0<1e-5 and err1<1e-5
    global_fit=joblib.load(R/f'population_direction_round40/fold{fold}_axis.joblib');a=global_fit['axis'];guard=global_fit['guard'];desired=float(ref.mean(0,dtype=float)@a+global_fit['length']);global_audit={}
    for m,pred in list(output.items())+[('baseline_replay',old_expanded)]:
        shift=.5*(desired-float(pred.mean(0,dtype=float)@a));targets=pred.astype(float)@a+shift
        results=[protected_decode(b,guard,a,t) for b,t in zip(pred,targets)];new=np.stack([p for p,d in results])
        assert np.array_equal(new>0,pred>0) and np.isfinite(new).all() and np.allclose(np.expm1(new.astype(float)).sum(1),10000,rtol=1e-6)
        if m=='baseline_replay':
            expected=np.load(R/f'population_direction_round40/fold{fold}_predictions.npz')['population_direction'];err2=float(np.max(abs(new-expected)));assert err2<1e-5
        else:output[m]=new
        global_audit[m]={'axis_shift':shift,'accepted':sum(d['accepted'] for p,d in results)}
    np.savez_compressed(OUT/f'fold{fold}_predictions.npz',**output,source_indices=src,target_indices=tgt)
    np.savez_compressed(OUT/f'fold{fold}_latent_predictions.npz',**latent,source_indices=src)
    full=evaluate(output,truth,ref,2026111900+fold);es=np.isin(labels[0][src],template['types']);ls=np.isin(labels[1][tgt],template['types'])
    shared=evaluate({m:p[es] for m,p in output.items()},truth[ls],ref[es],2026111900+fold)
    report={'fold':fold,'all_types':full,'shared_types':shared,'coupling_audit':coupling_audit,'generation_audit':audit,'global_audit':global_audit,
            'baseline_replay_errors':{'original':err0,'expanded50':err1,'scored_best':err2},'elapsed':time.monotonic()-begin,
            'prediction_sha256':{m:hashlib.sha256(p.tobytes()).hexdigest() for m,p in output.items()}}
    (OUT/f'fold{fold}_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'fold':fold,'all_types':full,'elapsed':report['elapsed']}),flush=True)
