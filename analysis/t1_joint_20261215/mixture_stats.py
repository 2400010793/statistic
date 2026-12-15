"""Post hoc reweighting comparisons. Pure Python, no raw input needed."""
from statistics import mean
import csv
from summarize import KEYS, SEEDS, same

PAIRS=(('trend','copy'),('risk','limited'),('risk','copy'),
       ('risk','equal_var'),('equal_var','limited'))
ARMS=('copy','trend','limited','risk','equal_var')
SPACES=('gene','pca')
METRICS=('mmd','cov2','mean_mse')
SCORES=('actual','source','target','cross','oracle')


def summarize_mixture(folder):
    with (folder/'mixture_records.csv').open(encoding='utf-8') as f:
        rows=[{k:(int(v) if k=='seed' else v if k in ('split','sample','space') else float(v))
               for k,v in r.items()} for r in csv.DictReader(f)]
    by={(r['split'],r['seed'],r['space'],r['sample']):r for r in rows}
    assert len(rows)==len(by)==600
    for r in rows:
        assert r['space'] in SPACES and r['sample'] in ARMS
        for m in METRICS:
            actual,src,tgt,cross,oracle=[r[m+'_'+label] for label in SCORES]
            assert min(src,tgt,actual,oracle)>0
            same(actual,src+oracle+cross)
            same(oracle,by[r['split'],SEEDS[0],r['space'],'copy'][m+'_oracle'])
    tables={}
    for sp in SPACES:
        tables[sp]={}
        for a,z in PAIRS:
            stats={}
            for m in METRICS:
                trials=[]
                for key in KEYS:
                    group={n:[by[key,s,sp,n] for s in SEEDS] for n in (a,z)}
                    def avg(arm,kind):return mean(r[m+'_'+kind] for r in group[arm])
                    den=avg(z,'actual')
                    out={kind:(avg(a,kind)-avg(z,kind))/den for kind in SCORES[:-1]}
                    same(out['actual'],out['source']+out['cross'])
                    out.update(split=key,mean_baseline=den,oracle_relative_to_baseline=avg(z,'oracle')/den-1,
                          all_negative=all(out[k]<0 for k in ['actual','source','target']))
                    trials.append(out)
                stats[m]=dict(cases=trials,all_negative=sum(r['all_negative'] for r in trials),
                     negative_counts={kind:sum(r[kind]<0 for r in trials) for kind in SCORES[:-1]})
            tables[sp][a+'__'+z]=stats
    return tables
