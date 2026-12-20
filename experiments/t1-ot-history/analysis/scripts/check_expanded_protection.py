"""Isolated residual-axis noise and future-start sensitivity, no API."""
from pathlib import Path
import sys,json,hashlib,itertools
import numpy as np
import scipy.sparse as sp
import joblib,anndata as ad
from protected_residual_decoder import protected_decode
from residual_axis_core import decode
from crosslabel_core import cosine
from shared_gene_axis_core import fit_shared_axis

ROOT=Path(__file__).resolve().parents[2];R=ROOT/'analysis/results';OUT=R/'expanded_protection_round36';mode=sys.argv[1];assert mode in ['null','sensitivity']
plan={'mode':mode,'scope':'Expanded-basis correction noise control or future-start sensitivity; no score calls.',
      'null':'Use saved round34 E9.5 A/B reference splits, re-fit noise axes outside each expanded50D basis. Deliberately do not apply the64-cell fallback in this stress control, so small-type noise is not hidden. Start from each independent probe itself, constrain its expanded50D state exactly, add half estimated residual displacement. Compare added full-gene motion norm with half the unshrunk A/B full-gene mean-difference norm; not a whole-model null test.',
      'sensitivity':'Reuse all-five-fit-excluded E9.5 probes. Replay original neural flow and source-anchor decoding, then apply protected residual correction. Compare full-gene mean-change cosine across five fits. Source anchors differ from the final legacy-anchor artifact.',
      'gates_before_run':{'null_macro_added_motion_over_raw_mean_shift_max':.1,'null_types_under_25percent_min':9,'sensitivity_macro_cosine_change_min':-.02,'sensitivity_worst_type_change_min':-.05,'max_PCA_coordinate_change':1e-5},
      'limits':['Null denominator is a raw sampling-noise reference, not zero biological error.','Same-time control reuses prior partitions.','NCC excluded from future sensitivity because only one common probe.','No future labels or significance claim.']}
(OUT/f'{mode}_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
a=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad');X=sp.csr_matrix(a.X);rows=[];audits=[]
if mode=='null':
    saved=joblib.load(R/'shared_gene_axis_round34/null_fits.joblib')
    for f in range(3):
        model=joblib.load(R/f'neural_validation_round16/fold{f}_neural_flow.joblib');V=model['pca_components'];Q=joblib.load(OUT/f'fold{f}_protection.joblib')['basis']
        for c in model['types']:
            fit=saved[f'{f}_{c}'];axis=fit_shared_axis(X[fit['early_indices']],X[fit['late_indices']],Q,seed=2026111801+f*100+model['types'].index(c));ix=fit['probes'];source=X[ix].toarray();target=source@axis['axis']+.5*axis['length']
            outputs=[protected_decode(x,Q,axis['axis'],t) for x,t in zip(source,target)];pred=np.stack([o[0] for o in outputs]);motion=float(np.linalg.norm(pred.astype(float)-source,axis=1).mean());reference=.5*float(np.linalg.norm(axis['history']))
            error=float(np.max(abs((pred.astype(float)-source)@Q.T)));assert error<=1e-5
            rows.append({'fold':f,'celltype':c,'n_probe':len(ix),'added_motion':motion,'raw_mean_shift_norm':reference,'ratio':motion/max(reference,1e-12),'max_PCA_error':error,'accepted':sum(d['accepted'] for _,d in outputs),'converged':sum(d['converged'] for _,d in outputs)})
        print(json.dumps({'null_fold':f}),flush=True)
    by=[{'celltype':c,'ratio':float(np.mean([r['ratio'] for r in rows if r['celltype']==c]))} for c in model['types']];macro=float(np.mean([r['ratio'] for r in by]));count=sum(r['ratio']<=.25 for r in by);gates={'macro':macro<=.1,'types':count>=9};result={'rows':rows,'by_type':by,'macro_ratio':macro,'types_under_guard':count,'gates':gates,'passed':all(gates.values())}
else:
    probes=np.load(R/'guarded_distribution_round33/sensitivity_probes.npz');oldmeans=np.load(R/'guarded_distribution_round33/sensitivity_means.npz');changes={}
    for f in range(5):
        model=joblib.load(R/f'neural_validation_round16/fold{f}_neural_flow.joblib');V=model['pca_components'];axes=joblib.load(OUT/f'fold{f}_heads.joblib');Q=joblib.load(OUT/f'fold{f}_protection.joblib')['basis']
        for k,c in enumerate(model['types']):
            ix=probes[c]
            if len(ix)<4:continue
            source=X[ix].toarray();origin=source@V.T;pos=origin.copy();onehot=np.zeros((len(ix),len(model['types'])));onehot[:,k]=1
            for step in range(8):
                feat=np.concatenate([(pos-model['center'])/model['scale'],onehot],axis=1).astype(np.float32);vel=model['network'].predict(feat)*model['scale'];vel*=np.minimum(1,model['caps'][c]/np.maximum(np.linalg.norm(vel,axis=1),1e-12))[:,None];pos+=.5/8*vel
            base=np.stack([decode(s,t,V)[0] for s,t in zip(source,pos)]);assert np.allclose((base.astype(float)-source).mean(0),oldmeans[f'{f}_{c}_original'],atol=1e-10)
            axis=axes[c];target=source@axis['axis']+.5*axis['length'];outputs=[protected_decode(b,Q,axis['axis'],t) for b,t in zip(base,target)];pred=np.stack([o[0] for o in outputs]);changes[f'{f}_{c}']=(pred.astype(float)-source).mean(0)
            error=float(np.max(abs((pred.astype(float)-base)@Q.T)));assert error<=1e-5
            audits.append({'fold':f,'celltype':c,'n_probe':len(ix),'max_PCA_error':error,'accepted':sum(d['accepted'] for _,d in outputs),'converged':sum(d['converged'] for _,d in outputs)})
        print(json.dumps({'sensitivity_fold':f}),flush=True)
    for c in model['types']:
        if len(probes[c])<4:rows.append({'celltype':c,'n_probe':len(probes[c]),'evaluated':False});continue
        before=float(np.mean([cosine(oldmeans[f'{i}_{c}_original'],oldmeans[f'{j}_{c}_original']) for i,j in itertools.combinations(range(5),2)]));after=float(np.mean([cosine(changes[f'{i}_{c}'],changes[f'{j}_{c}']) for i,j in itertools.combinations(range(5),2)]));rows.append({'celltype':c,'n_probe':len(probes[c]),'evaluated':True,'original':before,'protected':after,'change':after-before})
    tested=[r for r in rows if r['evaluated']];macro=float(np.mean([r['change'] for r in tested]));worst=min(r['change'] for r in tested);gates={'macro':macro>=-.02,'worst':worst>=-.05};result={'rows':rows,'audit':audits,'macro_change':macro,'worst_type_change':worst,'gates':gates,'passed':all(gates.values())};np.savez_compressed(OUT/'sensitivity_means.npz',**changes)
report={**plan,**result,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(OUT/f'{mode}_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['rows','audit','by_type']},indent=2),flush=True)
