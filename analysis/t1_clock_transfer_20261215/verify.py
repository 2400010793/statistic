"""Check aggregate records and decision rules with the Python standard library, no h5ad."""
from pathlib import Path
from math import isclose
from statistics import mean
import argparse
import hashlib
import json

HERE=Path(__file__).resolve().parent


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(out):
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    def load(s):return json.loads((out/(s+'.json')).read_text(encoding='utf-8'))
    def same(x,y):assert isclose(x,y,abs_tol=2e-10,rel_tol=1e-9),(x,y)
    def different(a,b):assert len(a)==len(b) and len(a)>0;return mean(1-u/v for u,v in zip(a,b))
    f,r,m,s,c,t,h=map(load,['freeze','results','mechanism','sensitivity','coarse','stress','geometry'])
    for row in (f,m,load('sensitivity_freeze'),load('coarse_freeze'),load('stress_freeze')):
        for name,value in row['code'].items():assert sha(HERE/name)==value,name
    assert sha(HERE/'evaluate.py')==r['eval_code']
    assert sha(HERE/'geometry.py')==h['code']
    assert sha(out/'freeze.json')==r['freeze_sha']
    assert sha(out/'results.json')==m['main_sha']==s['primary_sha']==c['primary_sha']==t['primary_sha']
    assert sha(out/'sensitivity_freeze.json')==s['manifest']
    assert sha(out/'coarse_freeze.json')==c['freeze_sha']
    assert sha(out/'stress_freeze.json')==t['freeze_sha']
    for name,value in h['inputs'].items():assert sha(out/name)==value
    for name,expected in {**f['frozen'],'eval_design.npz':r['eval_design']}.items():
        if (out/name).is_file():assert sha(out/name)==expected
    assert f['train_test_disjoint'] and f['train_per_stage']==12000
    assert [f['profiles'][a]['n'] for a in ('E8.5','E9.5')]==[16787,17057] and r['profiles']['n']==24979
    assert r['test_target']['n']==12979 and len(r['records'])==60
    for group in r['auc'].values():
        for key in ['early','transfer','refit_target_diagnostic']:
            a=group[key]
            x,y=a['origin_n'],a['target_n']
            assert [sum(x),sum(y)]==([4787,5057] if key=='early' else [5057,12979])
            same(a['auc'],sum(x[i]*y[j]*v for i,row in enumerate(a['all_pairs']) for j,v in enumerate(row))/(sum(x)*sum(y)))
            same(a['marginal_at_origin_mix'],sum(x[i]*x[j]*v for i,row in enumerate(a['all_pairs']) for j,v in enumerate(row))/sum(x)**2)
    def vals(arm,key):return [row[key] for row in r['records'] if row['arm']==arm]
    for arm in f['arms']:
        assert vals(arm,'seed')==f['pool_seeds']
        for triple,value in zip(vals(arm,'batch_mmd2'),vals(arm,'mmd2')):
            assert len(triple)==3
            same(mean(triple),value)
        for key in ('mmd2','cov_rel','tv','rmse'):
            x=vals(arm,key)
            same(mean(x),r['means'][arm][key])
            if arm=='random':continue
            ref=vals('random',key)
            same(different(x,ref),r['comparisons'][arm][key]['mean'])
            assert sum(a<b for a,b in zip(x,ref))==r['comparisons'][arm][key]['wins']
    clock=r['auc']['gene']
    same(clock['early']['auc'],f['early_auc']['gene'])
    q=r['comparisons']['later']['mmd2']
    assert r['decision']['predictive_gate']==(q['wins']>=10 and q['mean']>=.01 and r['means']['later']['mmd2']<r['means']['earlier']['mmd2'])
    assert r['decision']['large_ranking_drop']==(clock['early']['auc']>=.95 and clock['transfer']['auc']<.75)
    match=m['conditional']
    for key,x in match['means'].items():same(x,mean(v[key] for v in match['records']))
    u=match['means']
    same((u['coin']-u['counts_only'])/(u['coin']-u['later']),match['share_retained'])
    for v in match['records']:
        assert sum(v['counts'])==2000 and sum(v['available'])==4000 and all(i<=j for i,j in zip(v['counts'],v['available']))
    same(sum(x['auc_contribution'] for x in m['composition']['clusters']),m['composition']['shift'])
    assert len(m['partitions'])==9 and len(s['cases'])==10 and len(c['cases'])==5 and len(t['disjoint'])==6
    def confirm(arms):
        x=arms['random']
        for k,d in arms.items():
            assert len(d['mmd2_by_pool'])==12
            same(mean(d['mmd2_by_pool']),d['mmd2'])
            same(different(d['mmd2_by_pool'],x['mmd2_by_pool']),d['relative_drop'])
            if 'cov_rel_by_pool' in d:
                same(mean(d['cov_rel_by_pool']),d['cov_rel'])
                same(-different(d['cov_rel_by_pool'],x['cov_rel_by_pool']),d['cov_cost'])
    for row in [*s['metric'].values(),*s['cases'],*c['cases'],*t['budget']]:confirm(row['arms'])
    for x in [t['partitions'],*t['disjoint'].values()]:confirm(x)
    for key,arm in [('random','random'),('clock','later')]:
        for metric in ('mmd2','cov_rel','tv','rmse'):same(c['cases'][0]['arms'][key][metric],r['means'][arm][metric])
    for rec,soft in zip(c['cases'],t['budget']):
        assert rec['key']==soft['key']
        a=rec['arms']
        p=soft['arms']
        for metric in ('mmd2','cov_rel'):
            same(a['coarse'][metric],p['coarse'][metric])
        assert soft['soft_beats_both']==all(p['soft'][k]<p['matched'][k] for k in ('mmd2','cov_rel'))
        trip=rec['matched_clock']
        same((trip['coin']-trip['matched_count'])/(trip['coin']-trip['clock']),trip['retained'])
        same(a['coarse']['relative_drop']/a['clock']['relative_drop'],rec['coarse_ratio'])
        assert rec['keeps_80pct']==(rec['coarse_ratio']>=.8 and a['coarse']['relative_drop']>0)
    assert c['passed']==(sum(a['keeps_80pct'] for a in c['cases'])>=4)
    assert t['budget_gate']==(sum(a['soft_beats_both'] for a in t['budget'])>=4)
    b=t['coverage']
    n,m0=b['source_n'],b['source_cluster_n']
    same(b['expected_pair_upper'],1-(n-m0)*(n-m0-1)/(n*(n-1)))
    same(b['any_unique_upper'],m0/2000)
    same(b['target_frequency'],b['target_cluster_n']/b['target_n'])
    for series in b['actual_counts'].values():
        assert len(series)==12 and all(v<=u<=m0 for u,v in zip(b['real_pool_upper'],series))
    for row in h['axis_error'].values():
        for a in row['values']:
            same(a['cov_rel']**2,a['mse'])
            same(a['axis_mse']+a['remainder_mse'],a['mse'])
    for ctrl in t['nulls'].values():
        assert ctrl['at_least_mmd']==sum(z<=ctrl['original_mmd_v']+1e-12 for z in ctrl['mmd_v'])
    neg=c['scramble']
    assert len(neg['records'])==256 and neg['matched_or_better']==sum(a['mmd_drop']>=neg['unshuffled_mmd_drop'] for a in neg['records'])
    pairs=load('pair_check')
    assert sha(out/'coarse.json')==pairs['coarse_sha']
    for name,expected in pairs['code'].items():assert sha(HERE/name)==expected
    same(pairs['enumerated']['enumerated'],pairs['enumerated']['computed']['mmd_u'])
    assert len(pairs['cases'])==5
    for case,base in zip(pairs['cases'],c['cases']):
        assert case['key']==base['key'] and len(case['records'])==12
        z=case['means']
        for key,v in z.items():same(v,mean(a[key] for a in case['records']))
        same(case['retained'],(z['coin']-z['mmd_u'])/(z['coin']-z['clock']))
        same(z['coin'],base['matched_clock']['coin'])
        same(z['clock'],base['matched_clock']['clock'])
        assert all(0<=rec['expected_switches']<=rec['possible_pairs']<=2000 for rec in case['records'])
    assert pairs['all_majority']==all(a['retained']>=.5 for a in pairs['cases'])
    return dict(verified=True,primary_batches=12,primary_records=len(r['records']),complete_partitions=len(c['cases']),
        cross_gene_cases=len(t['disjoint']),scrambled_labelings=neg['n'],counts_retained=match['share_retained'],
        fixed_pairs_retained=pairs['cases'][0]['retained'],coarse_passed=c['passed'],matched_budget_passed=t['budget_gate'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'run_001')
    print(json.dumps(check(parser.parse_args().out),ensure_ascii=False,indent=2))
