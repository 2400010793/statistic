"""Fixed support/quadrature ablations on the cached round26 known-stage benchmark."""
from pathlib import Path
import json, hashlib
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
import anndata as ad
import joblib
from transport_refinement_core import bridge_head, weighted_branch
from crosslabel_core import forecast
from residual_axis_core import decode
from benchmark_metrics import mmd, variogram

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/results/transport_refinement_round27';OUT.mkdir(exist_ok=True)
OLD=ROOT/'analysis/results/positive_benchmark_round26'
METHODS=['independent_bridge','joint_bridge','weighted_branch','weighted_bridge']
PLAN={'methods':METHODS,'scope':'Development ablation reusing all round26 partitions and metrics; not an untouched confirmation or future validation.',
      'support_change':'Same corrected OT velocity learned at four positions late-(1-t)*velocity, t=0,1/3,2/3,1. Same bandwidth/cap; ridge multiplied by4 to keep total per-anchor weight constant.',
      'quadrature_change':'Use all early30-NN with exact frequency weights, rather than probability-proportional sampling without replacement then uniform OT. Same late anchors as baseline. Same epsilon rule and child self-reference.',
      'gates_before_run':{'mmd_relative_max':.95,'de500_relative_max':.98,'mean_relative_max':1.0,'variogram_relative_max':1.01,'mmd_type_wins_min':7,'mmd_fold_wins_min':3},
      'limits':['Known-stage conditional oracle labels, not lineage inference.','Previously examined data; exploratory architecture comparisons, not p-values.','Passing this check requires independent mechanism/null/sensitivity checks before candidate recommendation.','No parameter sweep or removal of failed cell types.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
old=json.loads((OLD/'validation_results.json').read_text());idx=np.load(OLD/'indices.npz')
X=[];labels=[]
for stage in ['E8.5','E9.5']:
    a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X.append(sp.csr_matrix(a.X));labels.append(a.obs['celltype'].astype(str).to_numpy())
shared=sorted(set(labels[0])&set(labels[1]));pairs=np.random.default_rng(20261208+99).integers(0,X[0].shape[1],size=(10000,2));rows=[]
if (OUT/'checkpoint.json').exists():
    rows=json.loads((OUT/'checkpoint.json').read_text())['rows']
for fold in range(3):
    rep=np.load(OLD/f'fold{fold}_representations.npz');V=rep['V'];ev=rep['metricV'];Z=[np.asarray(x@V.T) for x in X]
    for ci,c in enumerate(shared):
        if sum(r['fold']==fold and r['celltype']==c for r in rows)==len(METHODS):continue
        saved=joblib.load(OLD/f'fold{fold}_type{ci}_fits.joblib');assert saved['type']==c
        source=X[0][idx[f'f{fold}_{ci}_source']].toarray();truth=X[1][idx[f'f{fold}_{ci}_truth']].toarray();de=idx[f'f{fold}_{ci}_de'];sm=source.mean(0,dtype=float);tm=truth.mean(0,dtype=float);tz=truth@ev.T;tv=variogram(truth,pairs)
        train0=idx[f'f{fold}_train0'];train1=idx[f'f{fold}_train1'];early=train0[np.isin(labels[0][train0],[c,saved['partner']])];late=train1[labels[1][train1]==c]
        weighted=weighted_branch(Z[0],Z[1],early,late,saved['late_independent'])
        heads={'independent_bridge':bridge_head(saved['independent']), 'joint_bridge':bridge_head(saved['joint']['heads'][c]), 'weighted_branch':weighted,'weighted_bridge':bridge_head(weighted)}
        joblib.dump(heads,OUT/f'fold{fold}_type{ci}_fits.joblib',compress=3)
        for name,e in heads.items():
            target,_=forecast(source@V.T,e['anchors'],e['gram'],e['kernel_bandwidth_squared'],e['cap'],e['corrected_mean'],e['corrected_coef'],horizon=1.)
            values=source.copy();converged=0
            for j in range(len(source)):
                values[j],conv,accepted,niter=decode(source[j],target[j],V);converged+=conv
            pm=values.mean(0,dtype=float)
            row={'fold':fold,'celltype':c,'method':name,'gene_mean_rmse':float(np.sqrt(np.mean((pm-tm)**2))),'de500_rmse':float(np.sqrt(np.mean((pm[de]-tm[de])**2))),'mmd2':mmd(values@ev.T,tz),'variogram_rmse':float(np.sqrt(np.mean((variogram(values,pairs)-tv)**2))),'change_rank_correlation':float(spearmanr(pm-sm,tm-sm).statistic),'decoder_converged':int(converged),'n_source':len(source)}
            rows.append(row)
        print(json.dumps({'fold':fold,'type':c,'mmd':{r['method']:r['mmd2'] for r in rows[-4:]}}),flush=True)
        (OUT/'checkpoint.json').write_text(json.dumps({'rows':rows},indent=2)+'\n')
allrows=old['rows']+rows;metrics=['gene_mean_rmse','de500_rmse','mmd2','variogram_rmse'];summary={m:{k:float(np.mean([r[k] for r in allrows if r['method']==m])) for k in metrics} for m in ['copy','independent_branch','joint_boundary']+METHODS}
gates={};base=summary['independent_branch']
for m in METHODS:
    def wins(key,values):
        return sum(np.mean([r['mmd2'] for r in allrows if r['method']==m and r[key]==v])<np.mean([r['mmd2'] for r in allrows if r['method']=='independent_branch' and r[key]==v]) for v in values)
    rel={k:summary[m][k]/base[k] for k in metrics};tw=wins('celltype',shared);fw=wins('fold',range(3))
    g={'mmd':rel['mmd2']<=.95,'de':rel['de500_rmse']<=.98,'mean':rel['gene_mean_rmse']<=1,'variogram':rel['variogram_rmse']<=1.01,'types':tw>=7,'folds':fw>=3}
    gates[m]={'relative':rel,'type_wins':int(tw),'fold_wins':int(fw),'gates':{k:bool(v) for k,v in g.items()},'passed':bool(all(g.values()))}
report={**PLAN,'summary':summary,'comparisons':gates,'rows':allrows,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'validation_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'summary':summary,'comparisons':gates}),flush=True)
