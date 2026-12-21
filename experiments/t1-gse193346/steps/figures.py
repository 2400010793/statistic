"""Export three 16:9 classroom figures from the checked tables."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,patches,font_manager as fm
T,O=map(Path,sys.argv[1:3]); O.mkdir(exist_ok=True,parents=True)
def get(p):return pd.read_csv(next(T.glob(p+'*.csv')))
m=get('01_').query("sample=='main'").set_index('method')
p=get('02_').query("sample=='main'").set_index(['method','reference'])
d=get('03_').query("sample=='main'").pivot(index='draw',columns='method',values='total')
g=get('04_')
face=next(c for c in ['PingFang SC','Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','Arial Unicode MS']if c in {x.name for x in fm.fontManager.ttflist})
plt.rcParams.update({'font.family':[face,'DejaVu Sans'],'axes.unicode_minus':False,'figure.dpi':100})
ink='#122F42';sub='#415E70';muted='#577080';rule='#D0DEE1';pos='#007466';neg='#AC471F';blue='#345FAC';pale='#E9F4F0';grey='#F3F7F8';purple='#7762A1'
def text(x,y,s,sz=16,c=ink,b=False,a='left',num=False):
    ax.text(x,y,s,ha=a,va='center',fontsize=sz,color=c,fontfamily='DejaVu Sans' if num else face,weight='bold' if b else 'normal',zorder=5)
def line(x,y,x2,y2,c=rule,w=1,z=1,ls='-'):
    ax.plot([x,x2],[y,y2],lw=w,color=c,ls=ls,zorder=z,solid_capstyle='round')
def rect(x,y,w,h,c):ax.add_patch(patches.Rectangle((x,y),w,h,facecolor=c,lw=0,zorder=0))
def dot(x,y,c,r=7,open=False):
    ax.scatter([x],[y],s=r*r*1.9,facecolor='white' if open else c,edgecolor=c if open else 'none',lw=1.7,zorder=4)
def head(i,t,subline):
    global fig,ax
    fig,ax=plt.subplots(figsize=(16,9));fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,1600),ylim=(900,0));ax.axis('off');fig.set_facecolor('white')
    text(66,48,'统计学习   /   外部回测      '+i,15,pos,True)
    text(1534,48,'E14.5、E15.5、E16.5  预测  E18.5',15,sub,False,'right')
    text(64,110,t,30,ink,True)
    text(66,167,subline,17,sub);line(66,207,1534,207)
def finish(name,summary,foot='GSE193346  ·  C57BL/6 小鼠心脏  ·  每批 512 行，12 次配对重抽样  ·  同一个时间窗口'):
    rect(64,752,1472,74,pale);text(88,789,summary,17,pos,True)
    text(65,862,foot,13,sub)
    text(1535,862,'本地四项换算分  /  复制 = 50',13,sub,False,'right')
    fig.savefig(O/(name+'.png'),dpi=150);fig.savefig(O/(name+'_preview.png'),dpi=65);plt.close(fig)
def diff(k,ref,x0,scale,top):
    r=p.loc[(k,ref)]
    text(875,256,'对总分的加权贡献',19,ink,True)
    text(875,299,m.loc[k,'方案']+'  减  '+m.loc[ref,'方案'],14,sub)
    line(x0,348,x0,611,muted,1.25)
    text(x0,330,'0',12,muted,False,'center',True)
    for j,(key,nm) in enumerate([('DES','差异基因'),('DCS','变化方向'),('MMD','细胞分布'),('CSS','基因对差距')]):
        y=top+j*68;v=r[key+'贡献'];c=pos if v>0 else neg
        text(875,y,key,15,ink,True,num=True);text(950,y,nm,14,sub)
        rect(x0,y-10,v*scale,20,c)
        text(1533,y,f'{v:+.3f}',16,c,True,'right',True)
    line(875,633,1532,633)
    text(875,676,'总分均值差',16,ink,True);text(1533,676,f"{r['分差均值']:+.3f}",21,pos,True,'right',True)
def group():
    head('01    交叉估计','交叉分半后，参与修正的群从 2 个增至 11 个','交叉估计把 E15.5 分成两半，分别用于前后两段变化，再交换计算。两种方法都将系数限制在 0 到 0.5。')
    text(67,256,'截断前的群系数',19,ink,True)
    dot(371,256,neg,7,True);text(391,256,'普通回归',14,neg)
    dot(544,256,blue,7);text(564,256,'单次交叉',14,blue)
    zero=458;sc=563
    for x in [-.5,-.25,0,.25,.5]:
        v=zero+x*sc;line(v,322,v,715,muted if x==0 else rule,1.5 if x==0 else .7)
        text(v,301,('%g'%x),13,sub,False,'center',True)
    for i,row in g.iterrows():
        y=339+i*32.45;x1=zero+row['普通回归原值']*sc;x2=zero+row['交叉原值']*sc
        text(74,y,'群 '+str(i),14,sub)
        line(x1,y,x2,y,'#AFBEC8',2.2,2);dot(x1,y,neg,6,True);dot(x2,y,blue,6)
    line(813,241,813,715);diff('once','ols',1255,266,376)
    finish('图1_交叉估计','交叉分半的均分高 0.10 分，但只赢了 5 / 12 批。变化方向分在 12 批中都下降，抵消了大部分收益。')
def steps():
    head('02    两天的预测幅度','计划增量翻倍，细胞分布得分提高，总分却几乎没变','原方案和接下来两行用每个群自己的系数。最后两行用统一倍数。单基因的修正倍率都限制在 0.8 到 1.2。')
    xs=[550,720,890,1060,1230,1436]
    text(78,264,'最近一天增量的倍数',17,ink,True)
    for x,key,exp in zip(xs,['DES','DCS','MMD','CSS','总分','胜原方案'],['差异基因','方向','分布','基因对','越高越好','共 12 批']):
        text(x,248,key,16,ink,True,'center');text(x,281,exp,13,sub,False,'center')
    line(65,307,1535,307)
    keys=['copy','once','decay','twice','one','linear']
    names=['直接复制','原方案','第二天继续衰减','两次等量修正','各群统一走一步','各群按原速走两步']
    vals=['0','α','α + α²','2α','1','2']
    for i,(k,n,v) in enumerate(zip(keys,names,vals)):
        row=m.loc[k];y=[341,409,477,545,630,699][i]
        if i==1:rect(65,y-31,1470,62,pale)
        if i==4:line(65,587,1535,587,muted,1.2)
        text(80,y,n,16,pos if i==1 else ink,i==1)
        text(405,y,v,17,pos if i==1 else sub,True,'center',True)
        for j,(x,nm) in enumerate(zip(xs,['DES','DCS','MMD','CSS','总分'])):
            val=row[nm];best=np.isclose(val,m.loc[keys,nm].max()) and k!='copy'
            c=pos if best else neg if val<48 and k=='linear' and j==3 else ink
            text(x,y,f'{val:.2f}',17,c,best or j==4,'center',True)
        text(xs[-1],y,('—' if k=='once' else f"{int(row['胜原方案批数'])} / 12"),16,sub,False,'center',True)
    finish('图2_两天外推幅度','分群方案中，2α 的分布分每批都更好，总分只赢 6 批。统一走一步得 53.22 分，但基因对得分降至 47.83。')
def limits():
    head('03    系数边界','上限收紧到 0.25 后，差异基因的得分提高了','原方案最大的群系数只有 0.462。放宽 0.5 的上限不会改变预测，收紧到 0.25 则影响 3 个群、每批 69 行。')
    text(67,256,'相对原方案的总分差',19,ink,True)
    dot(415,256,'#A7BEC7',5);text(429,256,'单批',14,sub)
    dot(543,256,pos,7);text(560,256,'12 批均值',14,pos)
    xo=394;scale=191
    for val in [-1,-.5,0,.5,1,1.5]:
        xx=xo+val*scale;line(xx,329,xx,706,muted if val==0 else rule,1.5 if val==0 else .7)
        text(xx,309,f'{val:g}',13,sub,False,'center',True)
    for i,(key,lab) in enumerate([('cap10','上限 0.10'),('cap25','上限 0.25'),('cap40','上限 0.40'),('uncapped','取消上限'),('signed','允许负值')]):
        y=361+i*77;v=(d[key]-d.once).values
        text(66,y,lab,15,pos if i==1 else ink,i==1)
        line(xo+v.min()*scale,y,xo+v.max()*scale,y,'#D2E0E6',1.5)
        for j,val in enumerate(v):dot(xo+val*scale,y+((j*7)%12-5.5)*3.4,'#A7BEC7',4.6)
        dot(xo+v.mean()*scale,y,pos,7)
        text(798,y,'0.00' if abs(v.mean())<1e-10 else f'{v.mean():+.2f}',15,pos,True,'right',True)
    line(829,241,829,715);diff('cap25','once',1152,250,376)
    finish('图3_上限与负值','上限 0.25 在 12 批中都提高总分，同时每批的细胞分布得分都降低。换成每批 300 行，优势接近零。')

def hit():
    import json
    rec=json.loads((Path(__file__).parent/'des_draw9.json').read_text())
    assert rec['once']['hits']==['Crip1'] and rec['avg']['hits']==[] and 'Crip1' in rec['observed_up']
    head('04    评分案例','Crip1 从第 7 名移到第 8 名，为什么总分少了 12.5 分？','心腔均衡抽样第 9 批。实测有 7 个上调、1 个下调基因，因此每个方案的上调名单只取前 7 名。')
    text(70,255,'上调排名',16,sub,True)
    text(336,255,'单次交叉',17,ink,True,'center')
    text(631,255,'100 次交叉平均',17,ink,True,'center')
    line(65,287,771,287)
    rect(65,295,706,315,'#F0F7F5')
    for j in range(9):
        y=317.5+45*j
        text(119,y,str(j+1),15,sub,False,'center',True)
        for x,key in [(336,'once'),(631,'avg')]:
            gene=rec[key]['up_top9'][j];active=(gene=='Crip1')
            if active:rect(x-78,y-20,156,39,'#C8EBDD'if j==6 else '#FDE6D8')
            text(x,y,gene,17 if active else 15,(pos if j==6 else neg) if active else ink,active,'center',True)
    line(66,610,770,610,neg,1.6,3,'--')
    text(740,632,'落选',12,neg,False,'center')
    ax.annotate('',xy=(545,650),xytext=(422,590),arrowprops=dict(arrowstyle='->',lw=2,color=neg))
    line(813,245,813,712)
    text(863,255,'两份预测只有一份命中 Crip1',19,ink,True)
    text(863,312,'实测差异基因合计 8 个。另一半实测作预测，',15,sub)
    text(863,350,'也只命中 1 个，因而本批命中 1 个就得到满分。',15,sub)
    xs=[1210,1430]
    for x,nam in zip(xs,['单次交叉','100 次平均']):text(x,414,nam,15,sub,True,'center')
    line(865,440,1533,440)
    for i,(label,a,b) in enumerate([('同向命中数','1 / 8','0 / 8'),('DES 换算分','100','50'),('乘 25% 权重','25.0','12.5'),('四项总分','63.60','51.07')]):
        y=477+60*i
        text(865,y,label,16,ink,i==3)
        for j,v in enumerate([a,b]):text(xs[j],y,v,19 if i==3 else 17,pos if i==2 else ink,i>=2,'center',True)
        if i==2:line(865,y+31,1533,y+31)
    finish('图4_一个名次的影响','DES 一项就相差 12.50 分。均衡抽样的 12 批中，100 次平均赢了 8 批，均分却低 1.03 分。','GSE193346  ·  补充分析  ·  四个心腔各取 75 行  ·  第 9 批为事后选取的极端例子')
group();steps();limits();hit()
