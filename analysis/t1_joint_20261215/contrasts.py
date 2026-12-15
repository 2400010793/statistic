"""Single source of paired cross-study numbers used in the manuscript figures and guide."""
import argparse
from pathlib import Path
from statistics import mean

from summarize import KEYS, SEEDS, csv_read, csv_write, relative

HERE=Path(__file__).resolve().parent
METRICS=('gene_mmd','gene_cov','gene_u2','pca_mmd','pca_cov','pca_u2','pooled','within','equal','tv')
PAIRS=(
    ('copy_step','copy_raw'),('clock_raw','copy_raw'),('trend_raw','copy_raw'),
    ('trend_step','copy_raw'),('limited_raw','copy_raw'),('limited_step','copy_raw'),
    ('equal_var_raw','copy_raw'),('equal_var_step','copy_raw'),
    ('risk_raw','copy_raw'),('risk_step','copy_raw'),('risk_step','risk_raw'),
    ('risk_raw','limited_raw'),('risk_step','limited_step'),
    ('equal_var_raw','limited_raw'),('equal_var_step','limited_step'),
    ('risk_raw','equal_var_raw'),('risk_step','equal_var_step'),
    ('risk_step','copy_step'),('risk_raw','trend_raw'),('risk_step','trend_step'),
    ('near_raw','limited_raw'),('near_step','limited_step'))


def index(folder):
    rows=csv_read(folder/'records.csv')+csv_read(folder/'allocation_records.csv')
    data={}
    for r in rows:
        label=r['sample']+'_'+r['edit']
        sub=data.setdefault(r['split'],{}).setdefault(label,{})
        if r['seed'] in sub:
            assert r['sample']=='limited'
            continue
        sub[r['seed']]=r
    return {key:{name:[chunk[s] for s in SEEDS] for name,chunk in item.items()}
            for key,item in data.items()}


def rows(folder):
    data=index(folder)
    records=[]
    for key in KEYS:
        for a,b in PAIRS:
            x,y=data[key][a],data[key][b]
            for field in METRICS:
                valid=sum(u[field] is not None and v[field] is not None for u,v in zip(x,y))
                row=dict(split=key,method=a,baseline=b,metric=field,complete_pools=valid)
                for label,batch in [('method_mean',x),('base_mean',y)]:
                    vals=[v[field] for v in batch]
                    row[label]=None if None in vals else mean(vals)
                if valid==len(SEEDS):
                    d=relative(x,y,field)
                    row.update(relative_pct=d['mean']*100,lower=d['better'],
                               min_pct=d['low']*100,max_pct=d['high']*100)
                else:
                    row.update(relative_pct=None,lower=None,min_pct=None,max_pct=None)
                records.append(row)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    folder=p.parse_args().out
    dest=folder/'paired.csv'
    if dest.exists():raise FileExistsError(dest)
    csv_write(dest,rows(folder))
