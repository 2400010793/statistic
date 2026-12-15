"""Recompute summaries and cross-check archived inputs without h5ad files or packages."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from summarize import (KEYS,SAMPLES,SEEDS,read,digest,csv_read,same,summarize)
from allocation_stats import summarize_allocation

HERE=Path(__file__).resolve().parent
CLOCK=HERE.parent/'t1_clock_transfer_20261215'
UPSTREAM=CLOCK/'run_001'
EARLY=HERE.parent/'t1_readiness_20261215'


def hashes(folder,mapping):
    for name,sha in mapping.items():
        assert Path(name).name==name and digest(folder/name)==sha,name


def check_distribution(row):
    assert all(math.isfinite(x) for x in row.values() if isinstance(x,(float,int)))
    for sp in ('gene_','pca_'):
        def v(k):return row[sp+k]
        same(v('mmd'),mean(v('mmd_'+str(i)) for i in range(3)))
        same(v('cov')**2,(v('pred_norm')+v('target_norm')-2*v('inner'))/v('target_norm'))
        same(v('u2'),(v('pred_u')+v('target_u')-2*v('inner'))/v('target_u'))
        assert v('cov')>0 and v('target_norm')>0 and v('target_u')>0
        assert v('inner')**2 <= v('pred_norm')*v('target_norm')*(1+1e-10)
    assert 0<=row['tv']<=1 and 0<=row['missing']<=1
    if row['expected_mse'] is not None:
        same(row['expected_mse'],row['bias_mse']+row['sampling_mse'])
        assert row['bias_mse']>=0 and row['sampling_mse']>=0


def match_clock(rows):
    co=read(UPSTREAM/'coarse.json')['cases']
    st=read(UPSTREAM/'stress.json')['budget']
    delta=[]
    for r in rows:
        a=r['sample']
        if r['edit']!='raw' or a in ('near','far'):continue
        b=dict(copy='random',clock='clock',trend='coarse',limited='matched')[a]
        base=(st if a=='limited' else co)[KEYS.index(r['split'])]
        assert base['key']==r['split']
        values=base['arms'][b]
        for k,field in [('pca_mmd','mmd2'),('pca_cov','cov_rel'),('tv','tv'),('pooled','rmse')]:
            if field+'_by_pool' in values:
                val=values[field+'_by_pool'][SEEDS.index(r['seed'])]
                delta.append(abs(val-r[k]))
    assert len(delta)==696
    return max(delta)


def verify_base(folder,recomputed=False):
    f=read(folder/'freeze.json')
    rep=read(folder/'summary.json')
    meta=rep['provenance']
    rows=csv_read(folder/'records.csv')
    assert len(rows)==meta['records']==768
    assert f['inputs']==read(UPSTREAM/'freeze.json')['inputs']
    assert f['replicates']==SEEDS and len(f['cases'])==5
    hashes(HERE,f['scripts'])
    hashes(CLOCK,{'research.py':f['dependencies']['research.py']})
    hashes(EARLY,{'core.py':f['dependencies']['core.py']})
    if not recomputed:hashes(UPSTREAM,f['clock_freeze'])
    assert meta['freeze']==digest(folder/'freeze.json')
    target=read(UPSTREAM/'results.json')['target_hash']
    for sp,check in meta['checks'].items():
        body=check if sp=='means' else check['provenance']
        hashes(HERE,body['code'])
        assert body['target_sha']==target and body['freeze']==meta['freeze']
        if sp!='means':
            for k in ['cov','u','mmd']:assert check['direct']['max_error_'+k]<1e-9
    for j,case in enumerate(f['cases']):
        assert case['key']==KEYS[j] and len(case['swaps'])==12
        assert set(case['selection'])==set(SAMPLES)
        t=meta['targets'][case['key']]
        assert sum(t['group_n'])==12979 and sum(t['candidate_n'])==5057
        assert all(v>0 for v in t['group_n']+t['candidate_n'])
        for arm in ['near','far']:
            assert case['selection'][arm]['counts']==case['selection']['limited']['counts']
        for x in case['swaps']:
            assert len({v['swaps'] for v in x.values()})==1
            assert x['near']['mean_cost']<=x['limited']['mean_cost']<=x['far']['mean_cost']
        assert all(v['max_row_sum_error']<.1 for v in case['edit'].values())
    for r in rows:
        check_distribution(r)
        key=r['split']
        arm=r['sample']
        i=SEEDS.index(r['seed'])
        t=meta['targets'][key]
        q=f['cases'][KEYS.index(key)]['selection']
        counts=q[arm]['counts'][i]
        assert len(counts)==12 and sum(counts)==2000 and min(counts)==r['min_rows']
        assert all(0<=c<=v for c,v in zip(counts,t['candidate_n']))
        assert counts.count(0)==r['absent_n']
        assert (0 in counts)==(r['within'] is None)==(r['equal'] is None)
        omitted=[k for k in range(12) if min(val['counts'][i][k] for val in q.values())==0]
        same(r['common_excluded'],sum(t['group_n'][k] for k in omitted)/12979)
        same(r['missing'],sum(v for v,c in zip(t['group_n'],counts) if not c)/12979)
        same(r['tv'],sum(abs(v/12979-c/2000) for v,c in zip(t['group_n'],counts))/2)
        same(r['common_mse'],r['common']**2)
        if not omitted:same(r['within'],r['common'])
        if r['edit']=='raw':assert r['reclassified']==r['edit_rms']==0
        assert (r['expected_mse'] is not None)==(arm in ['copy','trend'])
    rebuilt=summarize(rows)
    assert {k:rep[k] for k in rebuilt}==rebuilt
    # Model averages are a convenience table. Its blank cells must match the missing support.
    with (folder/'models.csv').open(encoding='utf-8') as f0:
        table=list(csv.DictReader(f0))
    assert len(table)==len({(a['split'],a['model']) for a in table})==64
    for row in table:
        values=rebuilt['cases'][row.pop('split')]['methods'][row.pop('model')]
        assert set(row)==set(values)
        for k,v in values.items():
            if v is None:assert row[k]==''
            else:same(float(row[k]),v)
    maxerr=match_clock(rows)
    if not recomputed:assert maxerr<1e-9
    print('Joint study:',len(rows),'pool-level rows. 696 upstream comparisons, max |delta|',maxerr)
    print('Joint gates:',rebuilt['counts_out_of_five'])
    return f,meta,rows


def verify_allocation(folder,f,meta,rows):
    a=read(folder/'allocation_freeze.json')
    rep=read(folder/'allocation_summary.json')
    add=csv_read(folder/'allocation_records.csv')
    assert a['freeze']==meta['freeze'] and a['enumeration']['objectives_checked']==2
    assert rep['provenance']['allocation']==digest(folder/'allocation_freeze.json')
    assert rep['provenance']['target_sha']==meta['checks']['means']['target_sha']
    hashes(HERE,a['code'])
    hashes(HERE,rep['provenance']['code'])
    ctrl={(r['split'],r['edit'],r['seed']):r for r in rows if r['sample']=='limited'}
    assert len(ctrl)==120 and len(a['cases'])==len(KEYS)
    deltas=[]
    for r in add:
        check_distribution(r)
        key,seed,arm=r['split'],r['seed'],r['sample']
        j,i=KEYS.index(key),SEEDS.index(seed)
        c=a['cases'][j]
        assert c['key']==key and sum(c['n9'])==sum(c['n8'])==12000
        assert len(c['variance'])==len(c['trend'])==len(c['n8'])==len(c['n9'])==12
        z=c['batches'][i]
        assert z['seed']==seed and z['budget']==r['budget']==f['cases'][j]['swaps'][i]['limited']['swaps']
        score=[math.log((n+.5)/(b+.5)) for n,b in zip(c['n9'],c['n8'])]
        for t,v in zip(c['trend'],score):same(t,v)
        weights=[v/12000 for v in c['n9']]
        sel=f['cases'][j]['selection']
        base=sel['copy']['counts'][i]
        anchor=sel['limited']['counts'][i]
        assert z['limited_counts']==anchor
        def reward(count):return sum((x-y)*s for x,y,s in zip(count,base,score))
        def risk(count,equal=False):
            return sum(w*(1 if equal else v)/n for w,v,n in zip(weights,c['variance'],count))
        same(z['score_target'],reward(anchor))
        same(z['limited_pre_risk'],risk(anchor))
        same(z['limited_equal_risk'],risk(anchor,True))
        if arm=='limited':
            counts=anchor
            original=ctrl[key,r['edit'],seed]
            for k in ('pooled','tv','within','equal','pca_mmd','pca_cov','pca_u2','gene_mmd','gene_cov','gene_u2'):
                deltas.append(abs(original[k]-r[k]))
        else:
            opt=z[arm]
            assert opt['swaps']==r['budget'] and 0<=opt['gap']<=1.1e-6
            counts=opt['counts']
            same(opt['score_change'],reward(counts))
            assert z['score_target']-1e-6<=reward(counts)<=z['score_target']*1.01+1e-6
            same(opt['pre_risk'],risk(counts))
            same(opt['equal_risk'],risk(counts,True))
            eq=arm=='equal_var'
            assert risk(counts,eq)<=risk(anchor,eq)*(1+2e-6)
            objective=risk(counts,eq)/risk(base,eq)
            same(objective,opt['normalized_objective'])
            same(objective,opt['optimal_lower_bound'],5e-6)
        assert len(counts)==12 and sum(counts)==2000 and min(counts)==r['min_rows']>=1
        assert all(k==int(k) and k<=N for k,N in zip(counts,meta['targets'][key]['candidate_n']))
        assert r['missing']==0
        same(r['gain'],reward(counts))
        same(r['pre_risk'],risk(counts))
        same(r['tv'],sum(abs(v/12979-u/2000) for v,u in zip(meta['targets'][key]['group_n'],counts))/2)
        same(r['within_mse'],r['within']**2)
    assert len(deltas)==1200 and max(deltas)<1e-9
    rebuilt=summarize_allocation(add)
    assert {k:rep[k] for k in rebuilt}==rebuilt
    print('Allocation study:',len(add),'pool-level rows. 1200 repeated metrics, max |delta|',max(deltas))
    print('Allocation gates:',rebuilt['counts_out_of_five'])


def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'run_001')
    parser.add_argument('--recomputed',action='store_true',
        help='Independently recreated outputs may use different BLAS or library versions')
    args=parser.parse_args()
    f,meta,rows=verify_base(args.out,args.recomputed)
    verify_allocation(args.out,f,meta,rows)
    print('All aggregate checks passed.')


if __name__=='__main__':main()
