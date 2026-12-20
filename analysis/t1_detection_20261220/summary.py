from pathlib import Path
import csv,json,math,hashlib,sys
from statistics import mean
from collections import defaultdict
def read(f):
    with open(f,encoding='utf-8-sig')as q:return list(csv.DictReader(q))
def out(f,rows):
    with open(f,'w',encoding='utf-8-sig',newline='')as q:
        w=csv.DictWriter(q,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
weights={'des':.25,'dcs':.25,'mmd':.3,'css':.2}
def skill(x,low,up,k):
    sign=1 if k in ('des','dcs')else -1
    gap=sign*(up-low);assert gap>0 and math.isfinite(x)
    return 100*(gap/(gap+max(0,sign*(up-x))))
series=['copy','Q00','Q01','Q10','Q11','cluster','labels50']
names=dict(zip(series,['直接复制','最近配额','最近配额＋群内修正','趋势配额','趋势配额＋群内修正','固定参考＋群内修正','固定参考＋同名修正 0.50']))
labels={'base':'原输出','pois':'泊松重抽','mask':'仅用泊松位置','random':'等量随机删减','repeat':'泊松换种子','u20':'均匀删减 20%','u10':'均匀删减 10%','u30':'均匀删减 30%'}
batches={'main':12,'disjoint':9}
diffs=[('Q01.pois','Q01.base'),('Q01.pois','copy.base'),('Q01.random','Q01.pois'),('Q01.random','Q01.mask'),('Q01.pois','Q01.mask'),('Q01.repeat','Q01.base'),('Q01.u20','Q01.base'),('Q01.u20','Q01.pois'),('copy.pois','copy.base'),('copy.u20','copy.base')]
for t in ['base','pois','u20']:
    diffs.extend((a+'.'+t,b+'.'+t)for a,b in [('Q01','Q00'),('Q10','Q00'),('Q11','Q10'),('Q11','Q01'),('Q01','copy'),('Q11','copy')])
def run(short=False):
    for line in open('freeze.sha256'):
        h,f=line.split();assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    allrows=[];brief=[];pairs=[];cn=[]
    for batch,n in batches.items():
        groups=defaultdict(list)
        for i in range(1,n+1):
            raw=f'{batch}_{i:02}.csv'
            if short and not (Path(raw).exists()and Path('extra_'+raw).exists()):continue
            a=read(raw);b=read('extra_'+raw);assert len(a)==17 and len(b)==13
            dat={}
            for r in a+b:
                assert r['batch']==batch and int(r['draw'])==i
                key=r['arm']+'.'+r['mode']
                if key in dat:
                    assert all(abs(float(dat[key][k])-float(r[k]))<1e-6 for k in weights)
                dat[key]=r
            assert len(dat)==25
            lo=dat['copy.base'];hi=dat['upper.base']
            assert lo['ref']==lo['source'] and hi['upper']==hi['source']
            for key,r in dat.items():
                assert all(r[f]==lo[f] for f in ('ref','target','upper','target_nz_mean'))
                assert dat[r['arm']+'.base']['source']==r['source']
                assert dat['Q00.base']['source']==dat['Q01.base']['source'] and dat['Q10.base']['source']==dat['Q11.base']['source']
                s={k:float(r[k])for k in weights}
                u={k+'_skill':skill(s[k],float(lo[k]),float(hi[k]),k)for k in weights}
                total=sum(w*u[k+'_skill']for k,w in weights.items())
                if key in ('copy.base','upper.base'):assert set(u.values())=={50 if key=='copy.base' else 100}
                if r['arm']=='Q01'and r['mode']in ('mask','random'):
                    assert all(r[k]==dat['Q01.pois'][k] for k in ['nz_mean','nz_sd','p05','p95'])
                f={k:r[k]for k in ('batch','draw','arm','mode','seed','ref','source','target','upper')}
                metrics={k:float(r[k])for k in ('nz_mean','nz_sd','p05','p95','target_nz_mean','target_nz_sd','target_p05','target_p95')}
                v=dict(**f,**s,**u,total=total,**metrics);allrows.append(v)
                if key!='upper.base':groups[key].append(v)
        if not groups:continue
        for k,z in groups.items():
            assert short or len(z)==n
            b=dict(batch=batch,key=k,n=len(z),above=sum(i['total']>50 for i in z),**{j:mean(i[j]for i in z) for j in list(z[0])[9:]})
            brief.append(b);a,m=k.split('.')
            cn.append(dict(批次='原12批'if batch=='main' else '复核9批',来源与表达=names[a],检出处理=labels[m],总分=round(b['total'],4),超过50=b['above'],**{j.upper():round(b[j+'_skill'],4)for j in weights},平均检出=round(b['nz_mean'],1),批内标准差均值=round(b['nz_sd'],1)))
        for a,b in diffs:
            d=[x['total']-y['total']for x,y in zip(groups[a],groups[b])]
            w={k:mean((x[k+'_skill']-y[k+'_skill'])*v for x,y in zip(groups[a],groups[b]))for k,v in weights.items()}
            assert abs(sum(w.values())-mean(d))<1e-9
            pairs.append(dict(batch=batch,left=a,right=b,n=len(d),wins=sum(i>0 for i in d),diff=mean(d),minimum=min(d),maximum=max(d),**w))
    if short:
        print([(r['key'],round(r['total'],2)) for r in brief[:24]]);return
    assert len(allrows)==525 and len(brief)==48
    out('final.csv',allrows);out('means.csv',brief);out('paired.csv',pairs);out('成绩对照.csv',cn)
    print('OK: 21 panels, 24 methods plus upper benchmark. All anchors and paired sums verified.')
if __name__=='__main__':run('--peek' in sys.argv)
