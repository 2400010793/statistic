"""Export compact, spreadsheet-readable results and the offline briefing, without raw observations."""
import json
import base64
import csv
import argparse
from pathlib import Path
from statistics import mean
from verify import check

HERE=Path(__file__).resolve().parent


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def export(dest,name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(args):
    out=args.input
    check(out)
    dest=args.output
    tab=dest/'tables'
    tab.mkdir(exist_ok=True,parents=True)
    f,r,s,m,c,cf,t,tf,g=[read(out/(n+'.json')) for n in ('freeze','results','sensitivity',
        'mechanism','coarse','coarse_freeze','stress','stress_freeze','geometry')]
    full=[a for a in s['cases'] if a['mode']=='split']
    clocks=[{k:r['auc']['gene'][v]['auc'] for k,v in
        [('auc_early','early'),('transfer','transfer'),('refit','refit_target_diagnostic')]}]+full
    main_rows=[]
    per_pool=[]
    interactive=[]
    for j,(model,comp,budget,cases) in enumerate(zip(clocks,c['cases'],t['budget'],tf['budgets'])):
        arms={**comp['arms'],'soft':budget['arms']['soft'],'matched':budget['arms']['matched']}
        summ=dict(name=comp['key'],auc=[model['auc_early'],model['transfer'],model['refit']],
                  group_auc=[comp['auc_early'],comp['auc_transfer']],
                  retained=comp['matched_clock']['retained'],swaps=mean(cases['n_changed']),arms={})
        for name,a in arms.items():
            metrics={key:a[key] for key in ('mmd2','relative_drop','cov_rel','cov_cost','lower_pools','higher_cov_pools')}
            for mkey in ('tv','rmse'):
                if mkey in a:metrics[mkey]=a[mkey]
            summ['arms'][name]=metrics
            ea,ta=(model['auc_early'],model['transfer']) if name=='clock' else ((comp['auc_early'],comp['auc_transfer']) if name=='coarse' else ('',''))
            main_rows.append(dict(split=comp['key'],arm=name,early_auc=ea,transfer_auc=ta,
                     refitted_diagnostic_auc=model['refit'] if name=='clock' else '',**metrics))
            for k,seed in enumerate(f['pool_seeds']):
                line=dict(split=comp['key'],seed=seed,arm=name)
                for metric in ('mmd2','cov_rel','tv','rmse'):
                    if metric+'_by_pool' in a:
                        v=a[metric+'_by_pool'][k]
                        line[metric]=v
                        line[metric+'_relative_change']=v/arms['random'][metric+'_by_pool'][k]-1
                if name in ('soft','matched'):line['swaps']=cases['n_changed'][k]
                per_pool.append(line)
        interactive.append(summ)
    export(tab,'01_models_by_split',main_rows)
    export(tab,'02_all_pools',per_pool)
    exports=[]
    for j,rec in enumerate(m['composition']['clusters']):
        exports.append(dict(cluster=j,train8=cf['cases'][0]['n8'][j],train9=cf['cases'][0]['n9'][j],
            log_ratio=cf['cases'][0]['direction'][j],source_n=r['auc']['gene']['transfer']['origin_n'][j],
            target_n=r['auc']['gene']['transfer']['target_n'][j],source_share=rec['source'],
            target_share=rec['target'],clock_share_V=rec['picked'],coarse_share_V=c['coarse_all']['group'][j],
            source_top=rec['source_top'][0][0],target_top=rec['target_top'][0][0],
            target_top_n=rec['target_top'][0][1],within_auc=rec['auc_vs_same_source'],auc_shift=rec['auc_contribution']))
    export(tab,'03_clusters',exports)
    export(tab,'04_counts_randomization',[
        {k:v[k] for k in ['seed','random','random_b','coin','counts_only','later','earlier']}
        for v in m['conditional']['records']])
    export(tab,'05_robustness',[dict(test=test,case=k,arm=name,
        **{x:d[x] for x in ('mmd2','relative_drop','cov_rel','cov_cost','lower_pools','higher_cov_pools') if x in d})
        for test,sets in [('genes',t['disjoint']),('clusters',{'main':t['partitions']}),
                          ('feature_space',{k:t0['arms'] for k,t0 in s['metric'].items()})]
        for k,arms in sets.items() for name,d in arms.items()])
    ref=r['population']['all_rows']['random']
    rows=[]
    for j,rec in enumerate(c['scramble']['records']):
        for name,z in [('clock_labels',rec),('coarse_labels',t['nulls']['shuffled_labels']),
                      ('coarse_group_order',t['nulls']['shuffled_groups'])]:
            ms=z['mmd_v'] if z is rec else z['mmd_v'][j]
            cv=z['cov_rel'] if z is rec else z['cov_rel'][j]
            rows.append(dict(arm=name,seed=rec['seed']+(40000 if name=='coarse_group_order' else 0),
                        mmd_v=ms,cov_rel=cv,mmd_drop=1-ms/ref['mmd_v'],cov_cost=cv/ref['population_covariance_rel']-1))
    export(tab,'06_null_reference',rows)
    b=t['coverage']
    export(tab,'07_capacity',[dict(seed=seed,oracle_pair_cap=b['real_pool_upper'][j],
               **{name:v[j] for name,v in b['actual_counts'].items()}) for j,seed in enumerate(f['pool_seeds'])])
    pair=read(out/'pair_check.json')
    export(tab,'08_fixed_pairs',[dict(split=case['key'],**rec) for case in pair['cases'] for rec in case['records']])
    print('Aggregate tables:',len(main_rows),'summaries,',len(per_pool),'samples,',len(rows),'controls.')
    if args.tables_only:return
    # The prose describes the archived run. Do not silently relabel new results.
    for name in ('results','coarse','mechanism','sensitivity','pair_check','stress','geometry'):
        path=name+'.json'
        if read(out/path)!=read(HERE/'run_001'/path):
            raise ValueError('Brief is for the archived run only. Use --tables-only to export other results.')
    scores_path=next((p for p in [dest/'official'/'comparison.json',
           HERE.parents[1]/'official'/'comparison.json',
           HERE.parents[1]/'experiments'/'t1-e125-20261126'/'official'/'comparison.json'] if p.is_file()),None)
    if scores_path is None:raise FileNotFoundError('Place the saved official/comparison.json under the output root.')
    scores=read(scores_path)['metrics']['headline']
    h=(HERE/'brief_template.html').read_text(encoding='utf-8')
    for key in ('copylast','damped_group','difference'):
        h=h.replace('@@'+key+'@@',f'{scores[key]:.4f}')
    h=h.replace('@@splits@@',json.dumps(interactive,separators=(',',':')))
    for img in sorted((dest/'figures').glob('*.png')):
        h=h.replace('@@'+img.stem+'@@','data:image/png;base64,'+base64.b64encode(img.read_bytes()).decode())
    assert '@@' not in h
    (dest/'研究简报.html').write_text(h,encoding='utf-8')
    print('Wrote offline brief')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'run_001')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tables-only',action='store_true')
    main(parser.parse_args())
