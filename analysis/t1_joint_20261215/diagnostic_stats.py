"""Rebuild held-group comparisons with only the Python standard library."""
from statistics import mean

from summarize import KEYS, SEEDS, relative, same, read, csv_read

WIDTHS=(8,12,16)
B_ARMS=('copy','limited','risk','equal_var')
PAIRS=(('risk','limited'),('risk','copy'),('risk','equal_var'),('equal_var','limited'))
EDITS=('raw','step')


def boundary_summary(folder):
    info=read(folder/'boundary_counts.json')
    rows=csv_read(folder/'boundary_records.csv')
    by={(r['split'],r['block'],r['k'],r['seed'],r['sample'],r['edit']):r for r in rows}
    assert len(rows)==len(by)==4320
    assert len(info['cases'])==45
    result=[]
    for i,case in enumerate(info['cases']):
        key,b,k=case['key'],case['block'],case['k']
        assert (key,b,k)==(KEYS[i//9],i%9//3,WIDTHS[i%3])
        assert case['provenance']==info['provenance']
        assert len(case['target_n'])==len(case['source_n'])==k
        assert sum(case['target_n'])==12979 and sum(case['source_n'])==5057
        data={}
        for mode in EDITS:
            sets={n:[by[key,b,k,seed,n,mode] for seed in SEEDS] for n in B_ARMS}
            for j in range(12):
                for name in B_ARMS:
                    r=sets[name][j]
                    assert 0<=r['missing']<=r['excluded']+1e-10<=1+1e-10
                    assert (r['missing']>0)==(r['within'] is None)
                    if r['excluded']<1e-10:same(r['common'],r['within'])
                    same(r['excluded'],sets['copy'][j]['excluded'])
                    same(r['tv'],by[key,b,k,r['seed'],name,'raw']['tv'])
            paired={}
            for a,z in PAIRS:
                values={metric:relative(sets[a],sets[z],metric)['mean'] for metric in ['common','equal','tv']}
                values['within']=None if any(v['within'] is None for v in sets[a]+sets[z]) else (
                    relative(sets[a],sets[z],'within')['mean'])
                paired[a+'__'+z]=values
            data[mode]=paired
        result.append(dict(split=key,block=b,k=k,target_empty=case['target_n'].count(0),
                 missing_pools=sum(r['excluded']>1e-10 for r in sets['copy']),
                 max_excluded=max(r['excluded'] for r in sets['copy']),**data))
    summary={}
    counts={}
    for mode in EDITS:
        summary[mode]={}
        counts[mode]={}
        for a,z in PAIRS:
            name=a+'__'+z
            summary[mode][name]={}
            for metric in ['common','within','equal','tv']:
                values=[r[mode][name][metric] for r in result]
                valid=[v for v in values if v is not None]
                wins=[sum(v is not None and v<0 for v in values[i*9:i*9+9]) for i in range(5)]
                summary[mode][name][metric]=dict(n=len(valid),negative=sum(wins),wins=wins,
                    low=min(valid,default=None),high=max(valid,default=None),average=mean(valid) if valid else None)
                if metric=='common':counts[mode][name]=sum(w>=6 for w in wins)
    return dict(cases=result,summary=summary,counts_out_of_five=counts,
                passes={n:all(counts[m][n]>=4 for m in EDITS) for n in counts['raw']},
                incomplete=sum(r['missing_pools']>0 for r in result),
                max_excluded=max(r['max_excluded'] for r in result))
