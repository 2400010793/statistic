"""Pure Python summaries for the fixed-budget allocation diagnostic."""
from statistics import mean

from summarize import KEYS, SEEDS, relative

ARMS=('limited','risk','equal_var')
MODES=('raw','step')
METRICS=('within','equal','pooled','tv','pca_mmd','pca_cov','pca_u2',
         'gene_mmd','gene_cov','gene_u2','pre_risk','expected_mse','sampling_mse',
         'within_mse','bias_mse','min_rows','gain')


def summarize_allocation(rows):
    by={(r['split'],r['edit'],r['sample'],r['seed']):r for r in rows}
    assert len(rows)==len(by)==len(KEYS)*len(MODES)*len(ARMS)*len(SEEDS)==360
    cases={}
    for key in KEYS:
        cases[key]={}
        for mode in MODES:
            data={arm:[by[key,mode,arm,seed] for seed in SEEDS] for arm in ARMS}
            table={arm:{k:mean(r[k] for r in armrows) for k in METRICS}
                for arm,armrows in data.items()}
            paired={a+'__'+b:{k:relative(data[a],data[b],k) for k in METRICS}
                    for a,b in (('risk','limited'),('risk','equal_var'),('equal_var','limited'))}
            vs=paired['risk__limited']
            passed=vs['within']['mean']<0 and all(r['missing']==0 for r in data['risk'])
            tests=dict(primary=passed,
                controlled=passed and all(vs[k]['mean']<=.01 for k in ('pca_mmd','gene_mmd'))
                   and vs['gene_cov']['mean']<=0,
                variance_needed=paired['risk__equal_var']['within']['mean']<0,
                simple=paired['equal_var__limited']['within']['mean']<0)
            cases[key][mode]=dict(methods=table,paired=paired,tests=tests)
    totals={mode:{label:sum(d[mode]['tests'][label] for d in cases.values())
                 for label in cases['main'][mode]['tests']} for mode in MODES}
    gates={label:all(totals[m][label]>=4 for m in MODES) for label in totals['raw']}
    return dict(cases=cases,counts_out_of_five=totals,passes=gates)
