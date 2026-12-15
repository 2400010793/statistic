"""Audit all diagnostics and paired CSV tables using the Python standard library."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from summarize import KEYS, SEEDS, read, digest, same, csv_read
from verify import hashes, check_distribution
from contrasts import rows
from diagnostic_stats import boundary_summary
from mixture_stats import summarize_mixture
from profile_stats import profile_summary

HERE=Path(__file__).resolve().parent


def audit_boundaries(out,meta):
    f=read(out/'boundary_freeze.json')
    h=f['provenance']
    hashes(HERE,h['code'])
    assert h['allocation']==digest(out/'allocation_freeze.json') and h['freeze']==meta['freeze']
    assert len(f['cases'])==15
    for i,c in enumerate(f['cases']):
        j,b=divmod(i,3)
        assert c['key']==KEYS[j] and c['block']==b and c['seed']==26121540+10*j+b
        assert c['rows8']==(0 if b==2 else 1500) and c['rows8']+c['rows9']==3000
    base=read(out/'boundary_counts.json')
    assert base['provenance']['boundary']==digest(out/'boundary_freeze.json')
    assert base['provenance']['target']==meta['checks']['means']['target_sha']
    for row in base['cases']:
        assert row['target_indices']==meta['targets'][row['key']]['index_hash']
    b=boundary_summary(out)
    assert b==read(out/'boundary_summary.json')
    exceptions=read(out/'exceptions.json')
    assert exceptions['boundary_summary']==digest(out/'boundary_summary.json')
    assert exceptions['code']==digest(HERE/'exceptions.py')
    assert exceptions['target']==base['provenance']['target']
    cases=[v for v in b['cases'] if (v['raw']['risk__copy']['within'] or 0)>0]
    assert len(exceptions['cases'])==len(cases)
    for r,s in zip(exceptions['cases'],cases):
        assert all(r[k]==s[k] for k in ['split','block','k'])
        assert r['target_indices']==meta['targets'][r['split']]['index_hash']
        same(r['relative'],s['raw']['risk__copy']['within'])
        x,y=r['arms']['risk'],r['arms']['copy']
        same(r['relative'],mean(u/v-1 for u,v in zip(x['rmse'],y['rmse'])))
        for arm in (x,y):
            same(arm['weighted_mse'],mean(v*v for v in arm['rmse']))
            same(sum(arm['mean_count']),2000)
        for i,w in enumerate(r['weights']):
            same(w,r['target_n'][i]/12979)
            for name,v in r['difference'].items():
                same(v[i],w*(x[name][i]-y[name][i]))
            same(r['difference']['mse'][i],r['difference']['offset'][i]+r['difference']['dispersion'][i])
        same(sum(r['difference']['mse']),x['weighted_mse']-y['weighted_mse'])
    print('Boundary checks: 45 comparisons, 4320 rows, reversals vs copy',len(cases))


def audit_mixture(out,meta):
    m=read(out/'mixture_summary.json')
    h=m['provenance']
    hashes(HERE,h['code'])
    assert h['freeze']==meta['freeze'] and h['allocation']==digest(out/'allocation_freeze.json')
    assert h['target']==meta['checks']['means']['target_sha']
    assert len(m['direct_errors'])==3 and max(m['direct_errors'])<1e-10
    assert m['results']==summarize_mixture(out)
    old=csv_read(out/'records.csv')+csv_read(out/'allocation_records.csv')
    tv={(r['split'],r['seed'],r['sample']):r['tv'] for r in old if r['edit']=='raw'}
    with (out/'mixture_records.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            same(float(r['tv']),tv[r['split'],int(r['seed']),r['sample']])
    print('Mixture checks: 600 rows in two spaces, fixed weights and cross terms.')


def audit_contrasts(out):
    calculated=rows(out)
    with (out/'paired.csv').open(encoding='utf-8') as f:
        actual=list(csv.DictReader(f))
    assert len(actual)==len(calculated)==1100
    for r,v in zip(calculated,actual):
        for k,x in r.items():
            if x is None:assert v[k]==''
            elif isinstance(x,str):assert v[k]==x
            else:same(x,float(v[k]))
    print('Paired table: 1100 comparisons including missing support.')


def audit_profile(out,meta):
    f=read(out/'profile_freeze.json')
    a=read(out/'allocation_freeze.json')
    h=read(out/'profile_summary.json')
    hashes(HERE,f['code'])
    hashes(HERE,h['provenance']['code'])
    assert f['allocation']==digest(out/'allocation_freeze.json')
    assert h['provenance']['freeze']==digest(out/'profile_freeze.json')
    assert h['provenance']['target']==meta['checks']['means']['target_sha']
    assert f['direct']['permutations']==216
    same(f['direct']['calculated'],f['direct']['enumerated'])
    assert h['repeated']['n']==600 and h['repeated']['max_error']<1e-9
    origin=read(out/'freeze.json')
    for row in csv_read(out/'profile_records.csv'):
        check_distribution(row)
        j=KEYS.index(row['split'])
        i=SEEDS.index(row['seed'])
        assert f['cases'][j]['key']==a['cases'][j]['key']==row['split']
        b=f['cases'][j]['batches'][i]
        base=origin['cases'][j]['selection']['copy']['counts'][i]
        anchor=a['cases'][j]['batches'][i]
        assert b['seed']==row['seed'] and b['budget']==anchor['budget']
        counts=b['counts']
        assert sum(counts)==2000 and min(counts)==row['min_rows']>=1 and row['missing']==0
        assert row['edit']=='raw' and row['sample']=='profile'
        assert 0<=b['gap']<=1.1e-6 and b['changed_from_risk']<=2000
        same(b['quota_tv_from_risk'],sum(abs(x-y) for x,y in zip(counts,anchor['risk']['counts']))/4000)
        same(b['score_change'],sum(t*(x-y) for t,x,y in zip(a['cases'][j]['trend'],counts,base)))
        assert anchor['score_target']-1e-6<=b['score_change']<=1.01*anchor['score_target']+1e-6
        n9=a['cases'][j]['n9']
        co=f['cases'][j]['coefficient']
        def loss(c):return sum(n*v/k for n,v,k in zip(n9,co,c))
        same(loss(counts)/loss(base),b['normalized_objective'])
        assert loss(counts)<=loss(anchor['limited_counts'])*(1+2e-6)
        t=meta['targets'][row['split']]['group_n']
        same(row['tv'],sum(abs(x/2000-y/12979) for x,y in zip(counts,t))/2)
    calc=profile_summary(out)
    assert {k:h[k] for k in calc}==calc
    print('Row summary control: 60 pools, 600 recomputed reference values, gate count',calc['count'])


def main():
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'run_001')
    out=p.parse_args().out
    meta=read(out/'summary.json')['provenance']
    audit_contrasts(out)
    audit_boundaries(out,meta)
    audit_mixture(out,meta)
    audit_profile(out,meta)
    print('All diagnostic checks passed.')


if __name__=='__main__':main()
