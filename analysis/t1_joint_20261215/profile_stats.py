"""Post hoc control with row-shuffled variance. Recalculate comparisons from aggregate files."""
from summarize import KEYS, SEEDS, csv_read, relative
from statistics import mean

FIELDS=('within','equal','tv','pooled','pca_mmd','pca_cov','gene_mmd','gene_cov','pca_u2','gene_u2')
CONTROLS=('equal_var','risk','limited','copy')


def profile_summary(folder):
    extra=csv_read(folder/'profile_records.csv')
    old=csv_read(folder/'allocation_records.csv')+[r for r in csv_read(folder/'records.csv') if r['sample']=='copy']
    by={(r['split'],r['sample'],r['seed']):r for r in extra+old if r['edit']=='raw'}
    assert len(extra)==60 and len(by)==300
    out={}
    for key in KEYS:
        groups={name:[by[key,name,s] for s in SEEDS] for name in ['profile',*CONTROLS]}
        result={b:{k:relative(groups['profile'],groups[b],k) for k in FIELDS} for b in CONTROLS}
        keep={}
        for k in ['gene_mmd','gene_cov']:
            risk=-relative(groups['risk'],groups['equal_var'],k)['mean']
            only=-result['equal_var'][k]['mean']
            keep[k]=dict(risk=risk,profile=only,ratio=only/risk if risk>0 else None,
                         meets=risk>0 and only>=.8*risk)
        out[key]=dict(average={k:mean(r[k] for r in groups['profile']) for k in FIELDS},paired=result,
                        retention=keep,passed=all(x['meets'] for x in keep.values()))
    count=sum(r['passed'] for r in out.values())
    return dict(cases=out,count=count,passes=count>=4)
