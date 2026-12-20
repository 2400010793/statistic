"""Unpaired distribution-supervised map against a frozen complete decoding pipeline."""
from pathlib import Path
import ast,json,hashlib,time
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist,pdist
from scipy.stats import rankdata
from scipy.optimize import minimize
import joblib
import anndata as ad
from guarded_distribution_core import predict_guarded
from shared_gene_axis_core import fit_shared_axis
from residual_axis_core import decode,extend_target

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/shared_gene_axis_ablation34';OUT.mkdir(exist_ok=True)
OLD=ROOT/'analysis/results/neural_validation_round16';SPLIT=ROOT/'analysis/results/validation_round11';SEED=20261122
METHODS=['axis_zero_shift'];METRICS=['gene_mean_rmse','de500_shift_rmse','direction_partial_rank','mmd2_eval_pca30','eval_covariance_relative_error','all_gene_pair_variogram_mse','hvg_pair_variogram_mse','detection_mae']
PLAN={'scope':'Post-hoc mechanism ablation: same learned axis and21D decoder but zero historical shift along the added axis. Separates source-coordinate anchoring from learned mean dynamics; not a submission arm.',
'architecture':'Freeze20D guarded targets from round33. Estimate full training-type log-expression change, empirical-Bayes shrink by per-gene sampling variance, retain cross-half replicated residual outside PCA using four complementary splits and reliability-weighted nullspace contraction. Add one coordinate and jointly decode21D.',
'fixed':'Same checking cells, original frozen donors/anchors, gain bounds, normalization and other decoder parameters. No handpicked genes or types.',
'gate_before_run':{'MMD_vs_guarded_max':1.02,'DE_vs_guarded_max':.95,'mean_variogram_vs_guarded_max':1.01,'direction_change_vs_guarded_min':0.,'external_null_vs_guarded_motion_max':1.1,'external_null_type_guard_min':9},
'limits':['Uses published-stage training data only; no new external measurements.','Reliability is not biological replication.','Same previously explored outer folds; no future-stage accuracy guarantee.','Two components combine different information, but mean-trend continuation remains an assumption.']}
(OUT/'experiment_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
ns={'np':np,'cdist':cdist,'pdist':pdist,'rankdata':rankdata,'minimize':minimize,'LOG_GAIN_BOUND':np.log(2.),'REGULARIZATION':.1}
for file,names in [('fit_decoder_t1.py',['evaluate']),('fit_gaussian_transport_t1.py',['optimize']),('validate_neural_residual_pipeline.py',['mean','variance','mmd','vario','direction'])]:
    tree=ast.parse((ROOT/'analysis/scripts'/file).read_text())
    for name in names:
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),file,'exec'),ns)
mean,variance,mmd,vario,direction,optimize=[ns[k] for k in ['mean','variance','mmd','vario','direction','optimize']]
X=[];labels=[]
for stage in ['E8.5','E9.5']:
    a=ad.read_h5ad(ROOT/f'data/raw/T1/{stage}_RNA.h5ad');X.append(sp.csr_matrix(a.X));labels.append(a.obs['celltype'].astype(str).to_numpy())
shared=sorted(set(labels[0])&set(labels[1]));indices=np.load(OLD/'indices_targets_gene_means.npz');splits=np.load(SPLIT/'split_indices.npz');old=json.loads((OLD/'validation_results.json').read_text());rows=[];audits=[];t0=time.monotonic()
for fold in range(5):
    fitted=joblib.load(OLD/f'fold{fold}_neural_flow.joblib');V=fitted['pca_components'];ns['V']=V;Z=[np.asarray(x@V.T) for x in X];W=np.load(OLD/f'fold{fold}_evaluation_pca.npz')['components'];train=[splits[f'outer{fold}_stage{s}_train'] for s in range(2)];check=[splits[f'outer{fold}_stage{s}_check'] for s in range(2)];heads={};guarded_heads=joblib.load(ROOT/f'analysis/results/guarded_distribution_round33/fold{fold}_heads.joblib')
    for k,c in enumerate(shared):
        pair=fitted['pairs'][c];fit_rng=np.random.default_rng(2026111703+fold*100+k)
        ei=np.sort(fit_rng.choice(pair['early_indices'],min(256,len(pair['early_indices'])),replace=False));li=np.sort(fit_rng.choice(pair['late_indices'],min(256,len(pair['late_indices'])),replace=False))
        assert not len(np.intersect1d(ei,check[0])) and not len(np.intersect1d(li,check[1]))
        head={'axis_zero_shift':guarded_heads[c]['noise_guarded']}
        rr=np.random.default_rng(SEED+fold*100+k+1000);tr=[train[s][labels[s][train[s]]==c] for s in range(2)];ck=[check[s][labels[s][check[s]]==c] for s in range(2)];ix=[np.sort(rr.choice(t,min(cap,len(t)),replace=False)) for t,cap in zip(ck,[128,256])]
        for s in range(2):assert np.array_equal(ix[s],indices[f'f{fold}_t{k}_s{s}'])
        pos=indices[f'f{fold}_t{k}_original_target'];dist=cdist(pos,Z[0][tr[0]],'sqeuclidean');near=np.argsort(dist,axis=1)[:,:min(5,len(tr[0]))];donors=[]
        for nb,ddall in zip(near,dist):
            dd=ddall[nb];temperature=max(float(np.median(dd)),1e-8);prob=np.exp(-(dd-dd.min())/temperature);prob/=prob.sum();donors.append(tr[0][rr.choice(nb,p=prob)])
        donors=np.array(donors);assert np.array_equal(donors,indices[f'f{fold}_t{k}_donors'])
        raw=X[0][donors].toarray();residual=(pos-Z[0][donors])@V;gain=np.exp(np.clip(.5*residual/(raw+.25),-np.log(2),np.log(2)));anchor=(raw*gain).astype(float);linear=np.expm1(anchor);linear*=10000/linear.sum(1,keepdims=True);anchor=np.log1p(linear).astype(np.float32)
        if k==0:
            replay=np.stack([optimize(a,t)[0] for a,t in zip(anchor,pos)]);sha=hashlib.sha256(replay.tobytes()).hexdigest();expected=next(r['prediction_sha256'] for r in old['prediction_audit'] if r['fold']==fold and r['celltype']==c and r['method']=='original');assert sha==expected
            audits.append({'fold':fold,'baseline_replay_sha256':sha,'exact':True})
        axis=fit_shared_axis(X[0][tr[0]],X[1][tr[1]],V,seed=2026111801+fold*100+k);axis['early_indices']=tr[0];axis['late_indices']=tr[1];heads[c]=axis
        source=X[0][ix[0]].toarray();truth=X[1][ix[1]].toarray();truthz=truth@W.T;tcov=np.cov(truthz,rowvar=False,bias=True);bw=max(float(np.median(pdist(truthz,'sqeuclidean'))),1e-8);tm=truth.mean(0,dtype=float);sm=source.mean(0,dtype=float);de=np.argsort(abs(mean(X[1][tr[1]])-mean(X[0][tr[0]])))[-500:]
        hv=np.argsort(variance(sp.vstack([X[s][tr[s]] for s in range(2)])))[-200:];allpairs=rr.integers(0,source.shape[1],size=(20000,2));allpairs=allpairs[allpairs[:,0]!=allpairs[:,1]];hp=rr.integers(0,200,size=(2000,2));hp=hv[hp[hp[:,0]!=hp[:,1]]];tv=vario(truth,allpairs);th=vario(truth,hp)
        for m,e in head.items():
            goal=predict_guarded(Z[0][ix[0]],e)
            basis,extended=extend_target(source,goal,V,axis,horizon=0.);outputs=[decode(a,t,basis) for a,t in zip(anchor,extended)];pred=np.stack([o[0] for o in outputs]);pm=pred.mean(0,dtype=float);zp=pred@W.T
            assert np.isfinite(pred).all() and pred.min()>=0 and np.array_equal(pred>0,anchor>0)
            assert np.allclose(np.expm1(pred.astype(float)).sum(1),10000,rtol=1e-6)
            row={'fold':fold,'celltype':c,'method':m,'n_source':len(source),'gene_mean_rmse':float(np.sqrt(np.mean((pm-tm)**2))),'de500_shift_rmse':float(np.sqrt(np.mean((pm[de]-tm[de])**2))),'direction_partial_rank':direction(pm-sm,tm-sm,sm),'mmd2_eval_pca30':mmd(zp,truthz,bw),'eval_covariance_relative_error':float(np.linalg.norm(np.cov(zp,rowvar=False,bias=True)-tcov)/np.linalg.norm(tcov)),'all_gene_pair_variogram_mse':float(np.mean((vario(pred,allpairs)-tv)**2)),'hvg_pair_variogram_mse':float(np.mean((vario(pred,hp)-th)**2)),'detection_mae':float(np.abs((pred>0).mean(0)-(truth>0).mean(0)).mean()),'converged':sum(o[1] for o in outputs),'accepted':sum(o[2] for o in outputs)};rows.append(row)
        print(json.dumps({'fold':fold,'type':c,'mmd':{r['method']:r['mmd2_eval_pca30'] for r in rows[-2:]},'axis_length':axis['length'],'elapsed':round(time.monotonic()-t0)}),flush=True)
        (OUT/'checkpoint.json').write_text(json.dumps({'rows':rows,'audits':audits},indent=2)+'\n')
    joblib.dump(heads,OUT/f'fold{fold}_heads.joblib',compress=3)
other=json.loads((ROOT/'analysis/results/moving_shared_round29/validation_results.json').read_text())
guarded=json.loads((ROOT/'analysis/results/guarded_distribution_round33/validation_results.json').read_text());allrows=old['rows']+[r for r in other['rows'] if r['method']=='moving_debiased']+[r for r in guarded['rows'] if r['method']=='noise_guarded']+rows
summary={m:{k:float(np.mean([r[k] for r in allrows if r['method']==m])) for k in METRICS} for m in ['original','half_residual','moving_debiased','noise_guarded']+METHODS};comparisons={};base=summary['original']
for m in METHODS:
    rel={k:summary[m][k]/base[k] for k in METRICS if k!='direction_partial_rank'}
    def wins(key,values):return int(sum(np.mean([r['mmd2_eval_pca30'] for r in allrows if r['method']==m and r[key]==v])<np.mean([r['mmd2_eval_pca30'] for r in allrows if r['method']=='original' and r[key]==v]) for v in values))
    tw,fw=wins('celltype',shared),wins('fold',range(5));dc=summary[m]['direction_partial_rank']-base['direction_partial_rank']
    g={'mmd':rel['mmd2_eval_pca30']<=.9,'de':rel['de500_shift_rmse']<=1.01,'mean':rel['gene_mean_rmse']<=1.01,'variogram':rel['all_gene_pair_variogram_mse']<=1.01,'direction':dc>=-.01,'types':tw>=9,'folds':fw>=4}
    comparisons[m]={'relative':rel,'direction_change':dc,'type_wins':tw,'fold_wins':fw,'gates':g,'passed':all(g.values())}
axis_checks={}
for m in METHODS:
    base=summary['noise_guarded'];new=summary[m]
    g={'mmd':new['mmd2_eval_pca30']<=1.02*base['mmd2_eval_pca30'],'de':new['de500_shift_rmse']<=.95*base['de500_shift_rmse'],'mean':new['gene_mean_rmse']<=1.01*base['gene_mean_rmse'],'variogram':new['all_gene_pair_variogram_mse']<=1.01*base['all_gene_pair_variogram_mse'],'direction':new['direction_partial_rank']>=base['direction_partial_rank']}
    axis_checks[m]={'gates':g,'passed':all(g.values()),'relative_to_guarded':{k:new[k]/base[k] for k in METRICS if k!='direction_partial_rank'},'direction_change':new['direction_partial_rank']-base['direction_partial_rank']}
report={'plan':PLAN,'summary':summary,'comparisons':comparisons,'axis_checks':axis_checks,'rows':allrows,'baseline_replay_audit':audits,'elapsed_seconds':time.monotonic()-t0,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'core_sha256':hashlib.sha256((ROOT/'analysis/scripts/shared_gene_axis_core.py').read_bytes()).hexdigest()}
(OUT/'validation_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'summary':summary,'comparisons':comparisons,'axis_checks':axis_checks}),flush=True)
