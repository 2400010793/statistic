"""Rebuild all summary tables from ordinary CSV scores. No expression data needed."""
import numpy as np, pandas as pd, json, hashlib, sys
from pathlib import Path
P=Path(__file__).resolve().parent; O=Path(sys.argv[1]);O.mkdir(exist_ok=True,parents=True)
factors=['des','dcs','mmd','css'];w=np.array([.25,.25,.30,.20]);cols=[k+'_skill'for k in factors]
armnames={'copy':'同源复制','damped':'群内修正','trend':'趋势配额','trend_damped':'趋势配额加群内修正','ceiling':'上限参照'}
policies={'base':'保留检出','u20':'随机删减20%','pois':'泊松重抽'}
panels={'splits':'主比较 · 512行','unstratified':'不分层 · 300行','equal':'四腔各75 · 300行'}
groups=[];summary=[];contrasts=[];weights=[]
def addweight(name,delta):
 for k in range(4):
  rem=(delta@w-w[k]*delta[k])/(1-w[k])
  weights.append({'目标':name,'暂时去掉的指标':factors[k].upper(),'原分差按分项重算':round(float(delta@w),6),'去掉后其余权重按比例归一的分差':float(rem),'该项加权贡献':float(w[k]*delta[k])})
archive=json.loads((P/'receipt_summary.json').read_text())
dg=np.array(archive['official'][1]['values'])-np.array(archive['official'][0]['values'])
assert (dg>0).all() and abs(dg@w-archive['difference'])<1e-4
addweight('E12.5 官方回执',dg)
for nm,desc in panels.items():
 files=sorted((P/nm).glob('*.csv'));assert len(files)==12
 frame=pd.concat([pd.read_csv(x)for x in files],ignore_index=True)
 assert len(frame)==(13 if nm=='splits' else 7)*12
 assert not frame.duplicated(['draw','predictor','policy']).any()
 assert frame.invalid_anchors.isna().all() and frame.total.notna().all()
 for i,z in frame.groupby('draw'):
  assert z.score_half.nunique()==z.ceiling_half.nunique()==1 and z.iloc[0].score_half!=z.iloc[0].ceiling_half
  assert z[z.predictor.isin(['copy','damped'])].sources.nunique()==1
  for scope in (['copy','damped'],['trend','trend_damped']):
   for pol in ('base','u20'):
    r=z[z.predictor.isin(scope)&(z.policy==pol)]
    if len(r):assert len(r)==2 and r.sources.nunique()==r.zero_hash.nunique()==1
  b=z[(z.predictor=='copy')&(z.policy=='base')][factors].iloc[0].to_numpy()
  h=z[z.predictor=='ceiling'][factors].iloc[0].to_numpy()
  assert ((h-b)*[1,1,-1,-1]>0).all()
  f=np.abs(h-b)
  sc=100*f/(f+np.maximum((h-z[factors].to_numpy())*[1,1,-1,-1],0))
  np.testing.assert_allclose(sc,z[cols].to_numpy(),rtol=0,atol=2e-8)
  np.testing.assert_allclose(sc@w,z.total.to_numpy(),rtol=0,atol=2e-8)
 frame['panel']=nm;groups.append(frame)
 score={}
 for (arm,mode),g in frame.groupby(['predictor','policy'],sort=False):
  g=g.sort_values('draw');score[(arm,mode)]=g
  if arm=='ceiling':continue
  summary.append({'比较':desc,'方案':armnames[arm],'检出处理':policies[mode],'总分均值':g.total.mean(),'中位数':g.total.median(),'最低分':g.total.min(),'最高分':g.total.max(),'高于50批数':int((g.total>50).sum()),'批数':len(g),**{k.upper():g[k+'_skill'].mean()for k in factors},'每行检出均值':g.mean_detected.mean(),'各批检出标准差均值':g.sd_detected.mean(),'基因均值RMSE':g.rmse_full.mean(),**{k.upper()+'原始值':g[k].mean()for k in factors}})
 if nm=='splits':addweight('E18.5 外部回测',score['damped','base'][cols].mean().to_numpy()-50.)
 for x,y in [('damped.base','copy.base'),('damped.u20','damped.base'),('copy.u20','copy.base'),('damped.pois','damped.base'),('copy.pois','copy.base'),('damped.u20','copy.u20'),('damped.pois','copy.pois'),('trend.base','copy.base'),('trend_damped.base','damped.base'),('trend_damped.u20','copy.base'),('trend_damped.u20','copy.u20')]:
  a1,m1=x.split('.');a0,m0=y.split('.')
  if (a1,m1)not in score:continue
  u=score[a1,m1];v=score[a0,m0]
  dif=u.total.to_numpy()-v.total.to_numpy()
  comp=(u[cols].to_numpy()-v[cols].to_numpy())*w
  assert np.allclose(comp.sum(1),dif,atol=2e-9)
  contrasts.append({'比较':desc,'变化后':armnames[a1]+'·'+policies[m1],'变化前':armnames[a0]+'·'+policies[m0],'平均分差':dif.mean(),'中位分差':np.median(dif),'最小分差':dif.min(),'最大分差':dif.max(),'总分提高批数':int((dif>0).sum()),'批数':len(dif),**{k.upper()+'加权贡献':comp[:,i].mean()for i,k in enumerate(factors)},**{k.upper()+'提高批数':int((comp[:,i]>0).sum())for i,k in enumerate(factors)},'基因均值RMSE降低批数':int((u.rmse_full.to_numpy()<v.rmse_full.to_numpy()).sum())})
for f,d in [('两天预测_成绩.csv',pd.DataFrame(summary)),('两天预测_配对变化.csv',pd.DataFrame(contrasts)),('评分权重敏感性.csv',pd.DataFrame(weights)),('三组逐批成绩.csv',pd.concat(groups))]:
 d.to_csv(O/f,index=False,encoding='utf-8-sig',float_format='%.12g')
print('Verified',sum(map(len,groups)),'rows from',len(panels),'comparisons')
print(pd.DataFrame(contrasts).iloc[[0,1,3,10,11,18],:9].to_string(index=False))
print(pd.DataFrame(weights).round(5).to_string(index=False))
