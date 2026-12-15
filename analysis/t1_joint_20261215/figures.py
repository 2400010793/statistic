"""Recreate static figures from published aggregate records. No h5ad input."""
import argparse
import os
from pathlib import Path
from statistics import mean

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from contrasts import rows
from summarize import read, KEYS

HERE=Path(__file__).resolve().parent
NAVY='#102F42'
MUTED='#465E6C'
GREEN='#007768'
BLUE='#31599D'
RUST='#BB4F26'
LINE='#D7E1E6'
PALE='#F1F6F7'
font_names={f.name for f in fm.fontManager.ttflist}
font=next((s for s in [os.getenv('T1_CJK_FONT'),'PingFang SC','Noto Sans CJK SC',
                        'Microsoft YaHei','Source Han Sans SC','Heiti SC','Arial Unicode MS']
           if s in font_names),None)
if not font:raise SystemExit('Install a CJK font such as Noto Sans CJK SC or specify T1_CJK_FONT.')
mpl.rcParams.update({'font.family':font,'font.size':13,'text.color':NAVY,'axes.labelcolor':MUTED,
  'xtick.color':MUTED,'ytick.color':NAVY,'axes.unicode_minus':False,'axes.spines.top':False,
  'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
  'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,
  'svg.fonttype':'path','svg.hashsalt':'joint-20261215'})


def page(title,sub,note,detail=''):
    fig=plt.figure(figsize=(13.6,7.65),facecolor='white')
    fig.text(.042,.942,title,va='top',size=23,weight=600)
    fig.text(.043,.858,sub,va='top',size=13.5,color=MUTED)
    fig.add_artist(Line2D([.042,.962],[.144,.144],lw=1,color=LINE,transform=fig.transFigure))
    fig.text(.043,.107,note,va='center',size=12.5,weight=600)
    fig.text(.043,.053,detail,va='center',size=11.5,color=MUTED)
    return fig


def save(fig,out,name):
    for ext in ['png','svg']:
        kw={'metadata':{'Date':None}} if ext=='svg' else {}
        fig.savefig(out/(name+'.'+ext),facecolor='white',dpi=180,**kw)
    plt.close(fig)


def pct(v,dec=2):
    return f'{v:+.{dec}f}%'.replace('-','−')


def metric_axis(ax,ticks):
    ax.set_xticks(ticks,[f'{t:g}%'.replace('-','−') for t in ticks])
    ax.tick_params(axis='x',labelsize=11,pad=8)
    ax.grid(axis='x',color=LINE,lw=.8)
    ax.axvline(0,lw=1.1,color=NAVY)
    ax.set_facecolor('none')


def comparison(data,out):
    fig=page('同样选 2,000 行，改选规则改变了三种误差',
        '相对随机复制的平均配对变化。每列的零线是复制基线，负值表示改善。三列刻度不同。',
        '强选样有一批缺群，完整群内误差未定义。按方差分配后再修正表达，分布距离继续降低，协方差误差小幅回升。',
        'E10.5 主划分回顾  /  12 批等权  /  32,285 个基因  /  群内均值 RMSE 按目标频率加权。')
    source={(r['method'],r['metric']):r['relative_pct'] for r in rows(data)
            if r['split']=='main' and r['baseline']=='copy_raw'}
    methods=['trend_raw','limited_raw','equal_var_raw','risk_raw','risk_step']
    labels=['强选增长群','限额随机改选','只按频率分配','按频率和方差分配','再加表达修正']
    stats=[('gene_mmd','分布距离 MMD²',(-25.0,1.5),[-20,-15,-10,-5,0]),
           ('gene_cov','协方差误差',(-4.8,10.1),[-4,0,4,8]),
           ('within','群内均值 RMSE',(-1.8,1.95),[-1,0,1])]
    for i,(k,title,xlim,ticks) in enumerate(stats):
        ax=fig.add_axes([.228+.256*i,.23,.218,.493])
        ax.set(xlim=xlim,ylim=(4.45,-.45),yticks=range(5))
        ax.set_yticklabels(labels if i==0 else ['']*5,size=14)
        ax.set_title(title,pad=17,size=15,weight=600)
        ax.tick_params(axis='y',pad=10)
        metric_axis(ax,ticks)
        for j,a in enumerate(methods):
            x=source[a,k]
            if x is None:
                ax.text(.15,j,'缺群',color=MUTED,va='center',size=13)
                continue
            color=GREEN if x<0 else RUST
            ax.plot([0,x],[j,j],lw=4,c=color,alpha=.84,solid_capstyle='round')
            ax.scatter([x],[j],color=color,s=55,zorder=3)
            ax.annotate(pct(x),(x,j),xytext=((-7 if x<0 else 7),0),textcoords='offset points',
                       va='center',ha='right' if x<0 else 'left',fontsize=12.3,color=color,weight=600)
    save(fig,out,'01_tradeoffs')


def capacity(data,out):
    f=read(data/'freeze.json')['cases'][0]
    a=read(data/'allocation_freeze.json')['cases'][0]
    t=read(data/'summary.json')['provenance']['targets']['main']
    demand=np.array(t['group_n'])*2000/12979
    available=np.array(t['candidate_n'])
    copy=np.asarray(f['selection']['copy']['counts']).mean(0)
    trend=np.asarray(f['selection']['trend']['counts']).mean(0)
    risk=np.asarray([x['risk']['counts'] for x in a['batches']]).mean(0)
    assert list(np.flatnonzero(demand>available))==[0]
    fig=page('一个群需要约 311 行，但可用来源只有 72 行',
      '把 E10.5 真实比例换算到 2,000 行。左图列出全部 12 个群，右图单看来源不足的第 0 群。',
      '即使知道真实比例，5,057 个候选中也没有足够多的第 0 群细胞。两两配对还会进一步限制可选数量。',
      '主划分的早期表达聚类，群号不代表谱系。目标比例只用于诊断。每组抽取 2,000 行是本地设计。')
    ax=fig.add_axes([.084,.218,.444,.526])
    ax.set(xlim=(0,730),ylim=(11.7,-.8))
    y=np.arange(12)
    ax.barh(y,available,color='#BDD2DD',height=.58,label='可用候选总数')
    ax.scatter(demand,y,marker='|',s=186,lw=2.65,c=NAVY,label='按目标比例折算',zorder=3)
    ax.barh([0],available[:1],color=RUST,height=.58)
    ax.scatter(demand[0],0,marker='|',s=190,lw=3,c=RUST,zorder=4)
    ax.set_xticks([0,200,400,600])
    ax.set_yticks(y,[str(i) for i in range(12)])
    ax.tick_params(labelsize=11.5,pad=6)
    ax.grid(axis='x',color=LINE)
    ax.legend(loc='lower left',bbox_to_anchor=(-.036,1.005),ncol=2,frameon=False,fontsize=12,
              borderaxespad=0,columnspacing=1.1)
    ax.text(83,0,'72',va='center',color=RUST,weight=600,fontsize=11)
    ax.text(demand[0]+12,0,'311',va='center',color=RUST,weight=600,fontsize=11)
    bx=fig.add_axes([.70,.233,.237,.474])
    bx.set_title('第 0 群平均入选行数',fontsize=15,pad=20,weight=600)
    bx.set(xlim=(0,367),ylim=(4.47,-.52))
    bx.set_yticks(range(5),['目标折算','候选上限','随机复制','强选样','按方差分配'])
    bx.tick_params(axis='y',labelsize=12.5,pad=8)
    bx.set_xticks([0,100,200,300])
    bx.tick_params(axis='x',labelsize=11,pad=8)
    bx.grid(axis='x',color=LINE)
    ax.get_yticklabels()[0].set_color(RUST)
    nums=[demand[0],available[0],copy[0],trend[0],risk[0]]
    for i,(v,c) in enumerate(zip(nums,[NAVY,RUST,MUTED,BLUE,GREEN])):
        bx.barh(i,v,height=.36,color=c)
        bx.text(v+6,i,f'{v:.1f}' if i!=1 else f'{v:.0f}',va='center',color=c,weight=600,size=12)
    save(fig,out,'02_capacity')


def boundaries(data,out):
    b=read(data/'boundary_summary.json')
    assert b['incomplete']==0
    series=b['cases']
    fig=page('换 45 套评价分群，只有一套输给了随机复制',
        '原样表达下的目标频率加权群内 RMSE。每个点是同一套评价边界下 12 批的平均配对变化。',
        '每次划分各重学 3 套 PCA，每套分成 8、12、16 群。45 套比较都完整覆盖，没有删去缺失群。',
        '同一 E9.5 至 E10.5 时间段的敏感性分析。点的数量不能当成独立发育时段数。')
    for i,(code,name) in enumerate([('risk__limited','同预算随机改选'),('risk__copy','随机复制')]):
        n=b['summary']['raw'][code]['within']['negative']
        ax=fig.add_axes([.123+i*.44,.235,.39,.478])
        ax.set(xlim=(-2.68,1.78),ylim=(4.62,-.58))
        ax.set_yticks(range(5),['主划分','重划分 1','重划分 2','重划分 3','重划分 4'] if i==0 else ['']*5)
        ax.tick_params(axis='y',pad=10)
        ax.set_title(f'按方差分配相对{name}    {n}/45 改善',fontsize=14,pad=22,weight=600)
        metric_axis(ax,[-2,-1,0,1])
        for j,key in enumerate(KEYS):
            items=[c for c in series if c['split']==key]
            pts=np.array([100*v['raw'][code]['within'] for v in items])
            ax.hlines(j,pts.min(),pts.max(),lw=1,color='#B8C9D2',zorder=1)
            colors=np.where(pts<0,GREEN,RUST)
            ax.scatter(pts,j+np.linspace(-.24,.24,9),s=55,facecolors=colors,edgecolors='white',lw=.8,zorder=3)
            if any(pts>0):
                ax.annotate(pct(max(pts)),(max(pts),j),xytext=(-3,22),textcoords='offset points',
                     ha='center',va='bottom',fontsize=12,color=RUST,weight=600)
    save(fig,out,'03_boundaries')


def exception(data,out):
    case=read(data/'exceptions.json')['cases']
    assert len(case)==1
    r=case[0]
    assert (r['split'],r['block'],r['k'])==('split_4',2,8)
    diff=r['difference']
    i=int(np.argmax(diff['mse']))
    assert i==2
    a,b=r['arms']['copy'],r['arms']['risk']
    fig=page('反例中，抽样更稳定，群均值却离目标更远',
        '重划分 4，仅用 E9.5 学习的 8 群评价。按方差分配相对复制的群内 RMSE 上升 '+pct(r['relative']*100)[1:]+'。',
        '贡献最大的第 2 群占目标的 29.8%。随机复制与按方差分配的平均入选数分别为 '
        +f"{a['mean_count'][i]:.1f} 和 {b['mean_count'][i]:.1f} 行。",
        '图中分解 12 批的平均加权 MSE。均值偏离与批间波动是这 12 批的描述量，不估计跨胚胎偏差。')
    ax=fig.add_axes([.165,.238,.763,.477])
    y=np.arange(3)
    ax.set(xlim=(-78,207),ylim=(2.47,-.54))
    ax.set_yticks(y,['第 2 群','其他 7 群合计','全部 8 群'])
    ax.tick_params(axis='y',pad=15)
    ax.set_xticks([-50,0,50,100,150,200])
    ax.tick_params(axis='x',labelsize=11,pad=7)
    ax.grid(axis='x',color=LINE,lw=.8)
    ax.axvline(0,color=NAVY,lw=1.1)
    for k,label,c,offset in [('offset','均值偏离的平方',RUST,-.13),('dispersion','批间波动',GREEN,.13)]:
        v=np.asarray(diff[k])*1e6
        vals=[v[i],v.sum()-v[i],v.sum()]
        ax.barh(y+offset,vals,height=.20,color=c,label=label)
        for n,u in enumerate(vals):
            ax.text(u+(3 if u>0 else -3),n+offset,f'{u:+.1f}'.replace('-','−'),color=c,
                    va='center',ha='left' if u>0 else 'right',fontsize=12.3,weight=600)
    ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.02),ncol=2,frameon=False,borderaxespad=0,fontsize=13)
    fig.text(.925,.755,'加权 MSE 之差 × 10⁶',ha='right',size=12.5,color=MUTED)
    save(fig,out,'04_exception')


def stability(data,out):
    fig=page('五次划分的分布距离都下降，协方差有一次变差',
        '按方差分配并前推 0.25，相对随机复制。两项都在全基因 log1p(CP10K) 空间评价，负值表示改善。',
        '圆点是 12 批的平均配对变化。细线给出单批最低值与最高值，表达来源抽样的波动范围。',
        '回顾性分析，五次划分复用同一时段。范围不是置信区间。图中的方法没有 E12.5 官方得分。')
    vals=rows(data)
    for i,(metric,title,lim,ticks) in enumerate([
        ('gene_mmd','分布距离 MMD²',(-19,-.1),[-18,-15,-12,-9,-6,-3,0]),
        ('gene_cov','协方差相对误差',(-5.6,3.8),[-4,-2,0,2])]):
        ax=fig.add_axes([.132+i*.445,.241,.358,.48])
        rec=[r for r in vals if r['metric']==metric and r['method']=='risk_step' and r['baseline']=='copy_raw']
        lim=(min(lim[0],min(r['min_pct'] for r in rec)-.8),max(lim[1],max(r['max_pct'] for r in rec)+.8,0.05))
        ax.set(xlim=lim,ylim=(4.5,-.5))
        ax.set_yticks(range(5),['主划分','重划分 1','重划分 2','重划分 3','重划分 4'] if i==0 else ['']*5)
        ax.tick_params(axis='y',pad=12)
        ax.set_title(title,pad=20,weight=600,fontsize=15)
        metric_axis(ax,ticks)
        for j,r in enumerate(rec):
            v=r['relative_pct']
            color=GREEN if v<0 else RUST
            ax.hlines(j,r['min_pct'],r['max_pct'],color=color,alpha=.65,lw=2)
            ax.scatter(v,j,s=85,c=color,edgecolors='white',lw=.7,zorder=3)
            ax.annotate(pct(v),(v,j),xytext=(0,-9),textcoords='offset points',
                       va='top',ha='center',size=11.3,weight=600,color=color,
                       bbox=dict(facecolor='white',edgecolor='none',pad=.6))
    save(fig,out,'05_splits')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=HERE/'run_001')
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for plot in [comparison,capacity,boundaries,exception,stability]:plot(args.input,args.output)
    print('Exported five PNG and SVG pairs with',font)
