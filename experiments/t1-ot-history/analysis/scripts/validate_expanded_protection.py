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
from protected_residual_decoder import protected_decode
from expanded_protection_core import fit_protection,fit_expanded_axis
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/expanded_protection_round36';OUT.mkdir(exist_ok=True)
OLD=ROOT/'analysis/results/neural_validation_round16';SPLIT=ROOT/'analysis/results/validation_round11';SEED=20261122
METHODS=['protected_expanded_axis','expanded_zero_shift'];METRICS=['gene_mean_rmse','de500_shift_rmse','direction_partial_rank','mmd2_eval_pca30','eval_covariance_relative_error','all_gene_pair_variogram_mse','hvg_pair_variogram_mse','detection_mae']
PLAN={'scope':'One fixed extension of the old-best-preserving residual model; no grid, no API.',
'architecture':'Freeze original neural forecast. Protect the union of original PCA20 and30 components fitted to up to2000 latest-stage outer-training cells. Re-estimate the same reliability-shrunk gene axis in the nullspace of this50D basis. Joint constrained correction starts from the original decoded prediction.',
'rare_type_rule':'If either training stage has fewer than64 cells, apply no additional correction. This conservative rule is fixed now after observing the prior NCC evidence gap; not claimed to have preceded earlier exploratory data inspection.',
'late_direction_check':'On excluded E9.5 cells, calculate within-type rank correlation between the fitted residual axis and the historical PCA20 direction. This is not observed pseudotime, causal maturation or future truth. Never use it to handpick type masks.',
'gate_before_run':{'DE_vs_original_max':.95,'mean_MMD_variogram_vs_original_max':1.01,'direction_change_min':-.01,'max_protected_coordinate_change':1e-5,'enabled_acceptance_min':.95,'median_late_check_correlation_min':0,'positive_types_min':8},
'limits':['Latest-stage PCA is only a proxy for unknown future covariance, not the official truth-fitted basis.','All partitions reused, no independent embryo or future validation.','Expanded protection may remove genuine future dynamics.','Rare-type fallback sacrifices potential signal for unsupported extrapolation risk.']}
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
    fitted=joblib.load(OLD/f'fold{fold}_neural_flow.joblib');V=fitted['pca_components'];ns['V']=V;Z=[np.asarray(x@V.T) for x in X];W=np.load(OLD/f'fold{fold}_evaluation_pca.npz')['components'];train=[splits[f'outer{fold}_stage{s}_train'] for s in range(2)];check=[splits[f'outer{fold}_stage{s}_check'] for s in range(2)];heads={};protection=fit_protection(X[1][train[1]],V,seed=2026111706+fold);Q=protection['basis'];protection['global_sample_indices']=train[1][protection['sample_indices']];joblib.dump(protection,OUT/f'fold{fold}_protection.joblib',compress=3)
    for k,c in enumerate(shared):
        pair=fitted['pairs'][c];fit_rng=np.random.default_rng(2026111703+fold*100+k)
        ei=np.sort(fit_rng.choice(pair['early_indices'],min(256,len(pair['early_indices'])),replace=False));li=np.sort(fit_rng.choice(pair['late_indices'],min(256,len(pair['late_indices'])),replace=False))
        assert not len(np.intersect1d(ei,check[0])) and not len(np.intersect1d(li,check[1]))
        head={m:None for m in METHODS}
        rr=np.random.default_rng(SEED+fold*100+k+1000);tr=[train[s][labels[s][train[s]]==c] for s in range(2)];ck=[check[s][labels[s][check[s]]==c] for s in range(2)];ix=[np.sort(rr.choice(t,min(cap,len(t)),replace=False)) for t,cap in zip(ck,[128,256])]
        for s in range(2):assert np.array_equal(ix[s],indices[f'f{fold}_t{k}_s{s}'])
        pos=indices[f'f{fold}_t{k}_original_target'];dist=cdist(pos,Z[0][tr[0]],'sqeuclidean');near=np.argsort(dist,axis=1)[:,:min(5,len(tr[0]))];donors=[]
        for nb,ddall in zip(near,dist):
            dd=ddall[nb];temperature=max(float(np.median(dd)),1e-8);prob=np.exp(-(dd-dd.min())/temperature);prob/=prob.sum();donors.append(tr[0][rr.choice(nb,p=prob)])
        donors=np.array(donors);assert np.array_equal(donors,indices[f'f{fold}_t{k}_donors'])
        raw=X[0][donors].toarray();residual=(pos-Z[0][donors])@V;gain=np.exp(np.clip(.5*residual/(raw+.25),-np.log(2),np.log(2)));anchor=(raw*gain).astype(float);linear=np.expm1(anchor);linear*=10000/linear.sum(1,keepdims=True);anchor=np.log1p(linear).astype(np.float32)
        replay=np.stack([optimize(a,t)[0] for a,t in zip(anchor,pos)]);sha=hashlib.sha256(replay.tobytes()).hexdigest();expected=next(r['prediction_sha256'] for r in old['prediction_audit'] if r['fold']==fold and r['celltype']==c and r['method']=='original');assert sha==expected
        audits.append({'fold':fold,'celltype':c,'baseline_replay_sha256':sha,'exact':True})
        axis=fit_expanded_axis(X[0][tr[0]],X[1][tr[1]],Q,seed=2026111801+fold*100+k);axis['early_indices']=tr[0];axis['late_indices']=tr[1];heads[c]=axis
        source=X[0][ix[0]].toarray();truth=X[1][ix[1]].toarray();truthz=truth@W.T;tcov=np.cov(truthz,rowvar=False,bias=True);bw=max(float(np.median(pdist(truthz,'sqeuclidean'))),1e-8);tm=truth.mean(0,dtype=float);sm=source.mean(0,dtype=float);de=np.argsort(abs(mean(X[1][tr[1]])-mean(X[0][tr[0]])))[-500:]
        hv=np.argsort(variance(sp.vstack([X[s][tr[s]] for s in range(2)])))[-200:];allpairs=rr.integers(0,source.shape[1],size=(20000,2));allpairs=allpairs[allpairs[:,0]!=allpairs[:,1]];hp=rr.integers(0,200,size=(2000,2));hp=hv[hp[hp[:,0]!=hp[:,1]]];tv=vario(truth,allpairs);th=vario(truth,hp)
        for m,e in head.items():
            extra=source@axis['axis']+(axis['length'] if m=='protected_expanded_axis' else 0.)
            protected=[protected_decode(a,Q,axis['axis'],t) for a,t in zip(replay,extra)]
            outputs=[(o,d['converged'],d['accepted'],d['iterations']) for o,d in protected]
            pred=np.stack([o[0] for o in outputs]);pm=pred.mean(0,dtype=float);zp=pred@W.T
            preserve=float(np.max(abs((pred.astype(float)-replay.astype(float))@Q.T)))
            assert preserve<=1e-5
            historical=V@axis['history'];historical/=max(np.linalg.norm(historical),1e-12)
            latecorr=float(spearmanr((truth@V.T)@historical,truth@axis['axis']).statistic) if axis['enabled'] else None
            assert np.isfinite(pred).all() and pred.min()>=0 and np.array_equal(pred>0,anchor>0)
            assert np.allclose(np.expm1(pred.astype(float)).sum(1),10000,rtol=1e-6)
            row={'fold':fold,'celltype':c,'method':m,'n_source':len(source),'gene_mean_rmse':float(np.sqrt(np.mean((pm-tm)**2))),'de500_shift_rmse':float(np.sqrt(np.mean((pm[de]-tm[de])**2))),'direction_partial_rank':direction(pm-sm,tm-sm,sm),'mmd2_eval_pca30':mmd(zp,truthz,bw),'eval_covariance_relative_error':float(np.linalg.norm(np.cov(zp,rowvar=False,bias=True)-tcov)/np.linalg.norm(tcov)),'all_gene_pair_variogram_mse':float(np.mean((vario(pred,allpairs)-tv)**2)),'hvg_pair_variogram_mse':float(np.mean((vario(pred,hp)-th)**2)),'detection_mae':float(np.abs((pred>0).mean(0)-(truth>0).mean(0)).mean()),'realized_PCA_max_change':preserve,'axis_enabled':axis['enabled'],'late_check_correlation':latecorr,'converged':sum(o[1] for o in outputs),'accepted':sum(o[2] for o in outputs)};rows.append(row)
        print(json.dumps({'fold':fold,'type':c,'mmd':{r['method']:r['mmd2_eval_pca30'] for r in rows[-2:]},'axis_length':axis['length'],'enabled':axis['enabled'],'elapsed':round(time.monotonic()-t0)}),flush=True)
        (OUT/'checkpoint.json').write_text(json.dumps({'rows':rows,'audits':audits},indent=2)+'\n')
    joblib.dump(heads,OUT/f'fold{fold}_heads.joblib',compress=3)
other=json.loads((ROOT/'analysis/results/moving_shared_round29/validation_results.json').read_text())
guarded=json.loads((ROOT/'analysis/results/guarded_distribution_round33/validation_results.json').read_text());axis_old=json.loads((ROOT/'analysis/results/shared_gene_axis_round34/validation_results.json').read_text());allrows=old['rows']+[r for r in other['rows'] if r['method']=='moving_debiased']+[r for r in guarded['rows'] if r['method']=='noise_guarded']+[r for r in axis_old['rows'] if r['method']=='guarded_gene_axis']+rows
summary={m:{k:float(np.mean([r[k] for r in allrows if r['method']==m])) for k in METRICS} for m in ['original','half_residual','moving_debiased','noise_guarded','guarded_gene_axis']+METHODS};comparisons={};base=summary['original']
for m in METHODS:
    rel={k:summary[m][k]/base[k] for k in METRICS if k!='direction_partial_rank'}
    def wins(key,values):return int(sum(np.mean([r['mmd2_eval_pca30'] for r in allrows if r['method']==m and r[key]==v])<np.mean([r['mmd2_eval_pca30'] for r in allrows if r['method']=='original' and r[key]==v]) for v in values))
    tw,fw=wins('celltype',shared),wins('fold',range(5));dc=summary[m]['direction_partial_rank']-base['direction_partial_rank']
    g={'mmd':rel['mmd2_eval_pca30']<=.9,'de':rel['de500_shift_rmse']<=1.01,'mean':rel['gene_mean_rmse']<=1.01,'variogram':rel['all_gene_pair_variogram_mse']<=1.01,'direction':dc>=-.01,'types':tw>=9,'folds':fw>=4}
    comparisons[m]={'relative':rel,'direction_change':dc,'type_wins':tw,'fold_wins':fw,'gates':g,'passed':all(g.values())}
m='protected_expanded_axis';base=summary['original'];new=summary[m];rr=[r for r in rows if r['method']==m];active=[r for r in rr if r['axis_enabled']];corrtypes={c:float(np.mean([r['late_check_correlation'] for r in active if r['celltype']==c])) for c in sorted({r['celltype'] for r in active})}
gates={'de':new['de500_shift_rmse']<=.95*base['de500_shift_rmse'],'mean':new['gene_mean_rmse']<=1.01*base['gene_mean_rmse'],'variogram':new['all_gene_pair_variogram_mse']<=1.01*base['all_gene_pair_variogram_mse'],'mmd':new['mmd2_eval_pca30']<=1.01*base['mmd2_eval_pca30'],'direction':new['direction_partial_rank']>=base['direction_partial_rank']-.01,'preserved_PCA':max(r['realized_PCA_max_change'] for r in rr)<=1e-5,'accepted':sum(r['accepted'] for r in active)>=.95*sum(r['n_source'] for r in active),'late_correlation':float(np.median(list(corrtypes.values())))>=0,'positive_types':sum(x>0 for x in corrtypes.values())>=8}
report={'plan':PLAN,'summary':summary,'comparisons':comparisons,'protected_gates':gates,'protected_gate_passed':all(gates.values()),'late_check_correlation_by_type':corrtypes,'rows':allrows,'baseline_replay_audit':audits,'elapsed_seconds':time.monotonic()-t0,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'core_sha256':hashlib.sha256((ROOT/'analysis/scripts/expanded_protection_core.py').read_bytes()).hexdigest()}
(OUT/'validation_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'summary':summary,'protected_gates':gates,'late_check_correlations':corrtypes}),flush=True)
