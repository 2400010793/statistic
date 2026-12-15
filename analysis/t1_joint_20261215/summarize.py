"""Summarize paired records with the standard library. Losses are lower-is-better."""
import argparse
import csv
from pathlib import Path
import math
import hashlib
import json
from statistics import mean

HERE=Path(__file__).resolve().parent
KEYS=['main','split_1','split_2','split_3','split_4']
SAMPLES=['copy','clock','trend','limited','near','far']
PRIMARY=['copy','trend']
FIELDS=['pca_mmd','pca_cov','pca_u2','gene_mmd','gene_cov','gene_u2',
        'pooled','common','common_mse','within','equal','tv','missing','absent_n',
        'min_rows','cosine','edit_rms','reclassified','bias_mse','sampling_mse','expected_mse']
LOSS=['pca_mmd','pca_cov','pca_u2','gene_mmd','gene_cov','gene_u2','pooled','common','tv']
SEEDS=list(range(26121601,26121613))


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def same(a,b,tol=2e-10):
    assert math.isclose(a,b,abs_tol=tol,rel_tol=tol),(a,b)


def forms(name):return ['raw','step','reverse','pooled'] if name=='main' else ['raw','step']
def sources(edit):return SAMPLES if edit in ('raw','step') else PRIMARY


def join(folder):
    blocks=folder/'blocks'
    freeze=read(folder/'freeze.json')
    meta={}
    rows=[]
    frm=digest(folder/'freeze.json')
    for space in ['pca','gene']:
        meta[space]=read(blocks/space/'checks.json')
        h=meta[space]['provenance']
        assert h['space']==space and h['freeze']==frm
        for fn,v in h['code'].items():assert digest(HERE/fn)==v,fn
    assert meta['pca']['provenance']['target_sha']==meta['gene']['provenance']['target_sha']
    targets={}
    for j,key in enumerate(KEYS):
        m=read(blocks/'means'/(key+'.json'))
        assert m['case']==key and m['provenance']['freeze']==frm
        assert m['provenance']['target_sha']==meta['gene']['provenance']['target_sha']
        for fn,h in m['provenance']['code'].items():assert digest(HERE/fn)==h,fn
        meta['means']=m['provenance']
        targets[key]=dict(group_n=m['target_group_n'],index_hash=m['target_indices'],
                         candidate_n=m['source_group_n'])
        assert sum(m['target_group_n'])==12979 and sum(m['source_group_n'])==5057
        for mode in forms(key):
            d={sp:read(blocks/sp/(key+'_'+mode+'.json')) for sp in ['pca','gene']}
            for sp,v in d.items():
                assert v['case']==key and v['mode']==mode
                assert v['provenance']==meta[sp]['provenance']
                assert m['target_indices']==v['target_indices']
                assert list(v['arms'])==sources(mode)
                same(v['band'],freeze['cases'][j]['band' if sp=='pca' else 'band_full'])
            for arm in sources(mode):
                v=m['forms'][mode]['arms'][arm]
                for i,seed in enumerate(SEEDS):
                    row=dict(split=key,seed=seed,sample=arm,edit=mode)
                    for sp,block in d.items():
                        stats=block['arms'][arm]
                        for name,col in [('mmd','mmd'),('cov','cov'),('u2','cov_u2'),('inner','inner'),
                                         ('pred_norm','pred_norm'),('pred_u','pred_u')]:
                            row[sp+'_'+name]=stats[col][i]
                        for name in ['target_norm','target_u']:row[sp+'_'+name]=block[name]
                        for q,value in enumerate(stats['kernel_batches'][i]):row[f'{sp}_mmd_{q}']=value
                    same(v['cov_direct'][i],row['pca_cov'])
                    row['common_excluded']=m['common_excluded'][i]
                    for field in FIELDS[6:]:row[field]=v[field][i] if field in v else None
                    rows.append(row)
    return rows,dict(checks=meta,targets=targets,freeze=frm,records=len(rows))


def csv_write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def csv_read(path):
    with path.open(encoding='utf-8') as f:
        return [{k:(int(v) if k=='seed' else v if k in ('split','sample','edit')
                  else None if v=='' else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]


def method_table(data):
    out={}
    for label,chunk in data.items():
        rec={}
        for k in FIELDS+['common_excluded']:
            vals=[a[k] for a in chunk]
            rec[k]=None if None in vals else mean(vals)
        rec['incomplete_pools']=sum(a['absent_n']>0 for a in chunk)
        rec['max_missing']=max(a['missing'] for a in chunk)
        out[label]=rec
    return out


def relative(a,b,key):
    assert len(a)==len(b)==12
    assert [v['seed'] for v in a]==[v['seed'] for v in b]==SEEDS
    vals=[x[key]/y[key]-1 for x,y in zip(a,b)]
    return dict(mean=mean(vals),better=sum(v<0 for v in vals),low=min(vals),high=max(vals))


def summarize(rows):
    by={(r['split'],r['seed'],r['sample'],r['edit']):r for r in rows}
    assert len(rows)==len(by)==768
    cases={}
    for key in KEYS:
        x={arm+'_'+mode:[by[key,s,arm,mode] for s in SEEDS] for mode in forms(key) for arm in sources(mode)}
        table=method_table(x)
        pairs=[('copy_step','copy_raw'),('trend_raw','copy_raw'),('trend_step','copy_raw'),
            ('trend_step','trend_raw'),('trend_step','copy_step'),('clock_step','clock_raw'),
            ('limited_step','limited_raw'),('near_step','near_raw'),('near_raw','limited_raw'),
            ('near_step','limited_step'),('near_raw','far_raw'),('near_step','far_step')]
        if key=='main':
            for n in PRIMARY:
                pairs+=[(n+'_step',n+'_reverse'),(n+'_step',n+'_pooled')]
        dif={a+'__'+b:{k:relative(x[a],x[b],k) for k in LOSS} for a,b in pairs}
        tests={}
        for sp in ('pca','gene'):
            field=sp+'_mmd'
            tests['combined_'+sp]=all(table['trend_step'][field]<table[arm][field] and
                 dif['trend_step__'+arm][field]['better']>=10 for arm in ('copy_step','trend_raw'))
        for mode in ['raw','step']:
            rel=dif['near_'+mode+'__limited_'+mode]
            tests['guard_'+mode]=all(rel[k]['mean']<0 for k in ('pca_cov','gene_cov')) and rel['pca_mmd']['mean']<=.01
            contrast=dif['trend_'+mode+'__copy_'+mode]
            tests['trend_cost_'+mode]=all(contrast[k]['mean']>0 for k in ('pca_cov','gene_cov'))
        it={}
        for field in LOSS:
            a,b,c,d=[x[arm] for arm in ('copy_raw','copy_step','trend_raw','trend_step')]
            effects=[l[field]-m[field]-n[field]+r[field] for l,m,n,r in zip(d,c,b,a)]
            it[field]=dict(mean=mean(effects),negative=sum(v<0 for v in effects),
                edit_effect=mean((v[field]-u[field]+z[field]-w[field])/2 for u,v,w,z in zip(a,b,c,d)),
                selection_effect=mean((w[field]-u[field]+z[field]-v[field])/2 for u,v,w,z in zip(a,b,c,d)))
        cases[key]=dict(methods=table,paired=dif,interaction=it,tests=tests)
    total={k:sum(case['tests'][k] for case in cases.values()) for k in cases['main']['tests']}
    gates={k:v>=4 and (not k.startswith('trend_cost') or cases['main']['tests'][k]) for k,v in total.items()}
    return dict(cases=cases,counts_out_of_five=total,passes=gates)


def write_outputs(folder):
    if (folder/'summary.json').exists():raise FileExistsError('Use a new output directory')
    rows,meta=join(folder)
    csv_write(folder/'records.csv',rows)
    results=summarize(rows)
    lines=[]
    for key,case in results['cases'].items():
        for name,values in case['methods'].items():
            lines.append(dict(split=key,model=name,**values))
    csv_write(folder/'models.csv',lines)
    report=dict(provenance=meta,**results)
    save(folder/'summary.json',report)
    print('All cross-comparisons',results['counts_out_of_five'],results['passes'])
    for name,v in results['cases']['main']['methods'].items():
        print(name,*[round(v[k],6) for k in ['pca_mmd','pca_cov','gene_mmd','gene_cov','pooled','common']],
              'incomplete pools',v['incomplete_pools'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    write_outputs(parser.parse_args().out)
