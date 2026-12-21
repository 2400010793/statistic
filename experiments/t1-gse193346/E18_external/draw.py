"""Generate a 16:9 figure from the paired evidence and 12 outcome splits, with independent scales."""
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import sys,json,numpy as np,pandas as pd
from matplotlib import pyplot as plt, font_manager as fm,patches
P=Path(__file__).resolve().parent; O=Path(sys.argv[1])
CJK=next(f for f in ['PingFang SC','Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','Arial Unicode MS'] if f in {m.name for m in fm.fontManager.ttflist})
matplotlib.rcParams.update({'font.family':[CJK,'DejaVu Sans'],'axes.unicode_minus':False,'figure.dpi':100})
fig,ax=plt.subplots(figsize=(16,9));fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,1600),ylim=(900,0));ax.axis('off')
ink='#172E41';dim='#4C6476';rule='#D1DBE0';green='#007769';blue='#245CA4';hard='#A84A27';bg='#F7F9FA';fig.set_facecolor('white')
def t(x,y,txt,sz=15,col=ink,b=False,align='left',family=None):
 kw={} if not family else {'family':family}
 ax.text(x,y,txt,ha=align,va='center',fontsize=sz,weight='bold' if b else 'normal',color=col,**kw)
def line(x,y,x1,y1,col=rule,lw=1,style='-'):
 ax.plot([x,x1],[y,y1],color=col,lw=lw,ls=style,zorder=0)
def bar(x,y,w,h,c):ax.add_patch(patches.Rectangle((x,y),w,h,color=c,lw=0))
def n(x,y,s,sz=16,c=ink,b=True,a='left'):t(x,y,s,sz,c,b,a,'DejaVu Sans')
data=json.loads((P/'receipt_summary.json').read_text());summ=pd.read_csv(O/'三组逐批成绩.csv')
ss=summ[summ.panel=='splits']
t(65,58,'两天外推，哪些结果经过了实测检验？',29,ink,True)
t(67,114,'两次比较都固定来源细胞。左边是原始提交，右边用另一组有答案的小鼠心脏数据检验方法。',16,dim)
line(65,154,1535,154,ink,1.2);line(757,181,757,753)
t(65,205,'E12.5  ·  官方隐藏测试',21,green,True);t(810,205,'E18.5  ·  外部两天回测',21,blue,True)
for start,lo,tgt,c in [(65,8.5,12.5,green),(810,14.5,18.5,blue)]:
 yy=265
 for m in range(3):
  n(start+3+105*m,yy,f'E{lo+m:.1f}',14,dim,False)
  if m<2:t(start+85+105*m,yy,'+',14,dim)
 left=start+306;right=start+482
 ax.annotate('',xy=(right,yy),xytext=(left,yy),arrowprops={'arrowstyle':'-|>','lw':1.6,'color':c})
 t((left+right)/2,yy-16,'预测两天后',12,c,True,'center')
 n(right+16,yy,f'E{tgt:.1f}',15,c)
t(67,334,'复制',15,dim);n(132,334,'68.7773',21);t(313,334,'群内修正',15,dim);n(432,334,'69.5202',21,green)
t(67,404,'总分增加',16,ink,True);n(190,402,'0.7429',25,green);t(354,404,'分，四项均提高',16,ink,True)
t(67,463,'各项对总分的贡献（分，已乘权重）',14,dim)
for j,(name,v) in enumerate(zip(['差异基因  DES','变化方向  DCS','细胞分布  MMD','基因对结构  CSS'],data['contribution'])):
 y=518+57*j;t(67,y,name,14);bar(280,y-9,322*v/.43,18,green if j==2 else '#72AFA8');n(698,y,f'+{v:.3f}',15,green,True,'right')
t(67,741,'分布项贡献约 57%。去掉任一项，结论仍成立。',14,ink,True)
t(810,332,'本地按四项指标评分，每批复制校准为 50 分',16,ink,True)
t(810,384,'横线表示 12 批分数范围，圆点表示均分',14,dim);t(1528,384,'均分',14,dim,False,'right')
def tx(score):return 1040+(score-32)*18.6
for v in [35,40,45,50]:
 line(tx(v),424,tx(v),643,dim if v==50 else rule,1.1,'--'if v==50 else '-')
 n(tx(v),670,str(v),12,dim,False,'center')
for k,(a,p,lab,c) in enumerate([('copy','base','直接复制',dim),('damped','base','群内修正',blue),('damped','pois','修正＋泊松重抽',hard),('damped','u20','修正＋删减 20%',hard)]):
 z=ss[(ss.predictor==a)&(ss.policy==p)].total
 y=445+60*k
 t(810,y,lab,14,c,k==1)
 line(tx(z.min()),y,tx(z.max()),y,c,2.5)
 for q in [z.min(),z.max()]:line(tx(q),y-6,tx(q),y+6,c,1.4)
 ax.scatter(tx(z.mean()),y,s=110,c=c,lw=0,zorder=3)
 n(1528,y,f'{z.mean():.2f}',16,c,True,'right')
t(810,721,'群内修正 12 批都赢过复制，方向分却都下降。',14,ink,True)
t(810,753,'额外删减 20% 后，12 批都低于仅做群内修正。',14,ink,True)
line(65,792,1535,792,rule,1.2)
t(65,824,'两个实验分别计分，分数不能跨实验相减。E18.5 的 12 批来自同一目标日龄，无法给未提交的 E12.5 方案定分。',13,dim)
t(65,863,'资料来源  ·  Virtual Embryo Challenge T1 / UCSD Neil Chi 团队，Statistic 组 2026-11-26 回执  ·  GEO GSE193346（C57BL/6），组内回测',11.7,dim)
fig.savefig(O/'两天预测_两种证据.png',dpi=150)
fig.savefig(P/'check_chart.png',dpi=75)
