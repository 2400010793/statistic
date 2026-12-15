"""Render course exhibits from archived records. No download or data access."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

HERE=Path(__file__).resolve().parent
INK='#132f43'
MUTE='#4e6473'
GREEN='#006f6b'
AMBER='#b8522c'
LINE='#d8e2e7'
BLUE='#375b91'
PALE='#e9f4f2'
AVAILABLE={f.name for f in fm.fontManager.ttflist}
font=next((f for f in ('PingFang SC','Noto Sans CJK SC','Microsoft YaHei','Source Han Sans SC','Arial Unicode MS','Heiti SC','SimHei') if f in AVAILABLE),None)
if not font: raise SystemExit('Install Noto Sans CJK SC or another supported Chinese font to redraw the figures.')
plt.rcParams.update({'font.family':font,'font.size':12,'text.color':INK,'axes.labelcolor':INK,
    'xtick.color':MUTE,'ytick.color':INK,'axes.unicode_minus':False,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','svg.fonttype':'path',
    'svg.hashsalt':'T1-course-20261215','axes.axisbelow':True})


def load(path):return json.loads(path.read_text())


def export(fig,name,dest):
    for ext in ('png','svg'):
        opts={'metadata':{'Date':None}} if ext=='svg' else {}
        fig.savefig(dest/f'{name}.{ext}',dpi=220,facecolor='white',**opts)
    plt.close(fig)


def pair_plot(rows, labels, axis, name, dest, xlim, ticks):
    fig,ax=plt.subplots(figsize=(10.3,3.23))
    fig.subplots_adjust(left=.215,right=.874,top=.96,bottom=.255)
    ax.axvline(0,c=INK,lw=1.1)
    ax.set(xlim=xlim,ylim=(len(rows)-.5,-.5),yticks=range(len(rows)),yticklabels=labels)
    ax.set_xticks(ticks,[f'{v:g}%' for v in ticks])
    ax.grid(axis='x',color=LINE,lw=.8)
    for i,v in enumerate(rows):
        v=np.array(v)*100
        col=GREEN if v.mean()>0 else AMBER
        ax.hlines(i,min(v),max(v),lw=1.8,color=col,alpha=.5)
        ax.scatter(v,i+np.linspace(-.17,.17,len(v)),s=28,fc=col,ec='white',lw=.45,alpha=.72)
        ax.scatter(v.mean(),i,s=90,marker='D',fc=col,ec='white',lw=.85,zorder=5)
        ax.text(1.02,i,f'{v.mean():+.3f}%',transform=ax.get_yaxis_transform(),va='center',weight='bold',color=col)
    ax.set_xlabel(axis,labelpad=8)
    export(fig,name,dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=HERE.parents[1])
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    dest=args.output
    dest.mkdir(exist_ok=True,parents=True)
    run=HERE/'run_002'
    f,r,s=[load(run/file) for file in ('fit.json','results.json','sensitivity.json')]
    ab=load(args.repo/'analysis/report_preparation_20261210/damped_component_ablation/run_002/summary.json')
    off=load(args.repo/'experiments/t1-e125-20261126/official/comparison.json')['metrics']
    counts={**f['counts'],'E10.5':r['target']['counts']}
    mat=np.array([100*np.array(v)/sum(v) for v in counts.values()])
    fig,ax=plt.subplots(figsize=(10.3,2.85))
    fig.subplots_adjust(left=.093,right=.981,top=.825,bottom=.155)
    ax.imshow(mat,cmap=LinearSegmentedColormap.from_list('t1',['#f3f7f7','#bce0db','#046961']),
              aspect='auto',vmin=0,vmax=20,interpolation='nearest')
    ax.set_xticks(range(12),[f'簇 {k}' for k in range(12)])
    ax.xaxis.tick_top()
    ax.set_yticks(range(3),list(counts.keys()))
    for j in range(3):
        for k in range(12):
            ax.text(k,j,f'{mat[j,k]:.1f}',ha='center',va='center',color='white' if mat[j,k]>14 else INK,
                    fontsize=12.5,weight='bold' if k==6 else 'normal')
    for j in (.5,1.5):
        ax.axhline(j,color='white',lw=3)
    for k in np.arange(.5,11.5,1):
        ax.axvline(k,color='white',lw=2)
    fig.text(.094,.028,'各阶段内部占比（%）',fontsize=11,color=MUTE)
    export(fig,'01_composition',dest)
    idx={(a['arm'],a['seed']):a for a in r['records']}
    data=[np.array([1-idx[arm,k]['within']/idx['copy',k]['within'] for k in f['source_seeds']])
          for arm in ('reverse','forward','larger')]
    pair_plot(data,['反向 0.25','前推 0.25','前推 0.50'],'相对同源 CopyLast 的群内 RMSE 降幅（正值表示改善）',
              '02_step',dest,(-2.55,.7),[-2.5,-2,-1.5,-1,-.5,0,.5])
    data=[[p['relative_rmse_improvement'] for p in ab['comparisons'][name]['paired']]
          for name in ('copylast','global_cross','group_naive')]
    pair_plot(data,['对比原样复制','对比共同系数','对比未校正群系数'],'群级交叉校正的群内 RMSE 降幅（正值表示改善）',
              '03_calibration',dest,(-.23,1.03),[-.2,0,.2,.4,.6,.8,1])

    # Sampling diagram in MSE units. No claims about the official scoring scale.
    q=r['risk']
    sizes=['1000','2000','5000','17057']
    fig,axs=plt.subplots(1,2,figsize=(10.3,3.55))
    fig.subplots_adjust(top=.78,bottom=.18,left=.055,right=.974,wspace=.32)
    for ax in axs: ax.grid(axis='y',color=LINE)
    ax=axs[0]
    v=[100*q['copy']['sizes'][size]['share'] for size in sizes]
    bars=ax.bar(range(4),v,width=.56,color=[BLUE,GREEN,BLUE,MUTE])
    ax.bar_label(bars,[f'{z:.1f}%' for z in v],padding=3,fontsize=11)
    ax.set_xticks(range(4),['1,000','2,000','5,000','全源'])
    ax.set_yticks([0,10,20],['0','10%','20%'])
    ax.set_title('复制法期望 MSE 中的抽样占比',loc='left',pad=12,fontsize=13)
    ax.set_ylim(0,27)
    ax=axs[1]
    residual=(q['copy']['residual_mse']-q['forward']['residual_mse'])*1e6
    change=[1e6*(q['copy']['sizes'][n]['sampling_mse']-q['forward']['sizes'][n]['sampling_mse']) for n in sizes]
    ax.bar(range(4),[residual]*4,width=.56,color=INK,label='全源均值误差降低')
    ax.bar(range(4),change,width=.56,bottom=residual,color=GREEN,label='抽样方差降低')
    ax.set_xticks(range(4),['1,000','2,000','5,000','全源'])
    ax.set_ylim(0,33)
    ax.set_title('前推 0.25 降低的期望 MSE（单位为百万分之一）',loc='left',pad=12,fontsize=11.8)
    ax.legend(loc='upper right',frameon=False,fontsize=10.5,borderaxespad=0)
    fig.text(.5,.025,'每批预测的源细胞数',ha='center',fontsize=11,color=MUTE)
    export(fig,'04_sampling',dest)
    fig,ax=plt.subplots(figsize=(10.3,3.35))
    fig.subplots_adjust(top=.84,left=.12,right=.96,bottom=.25)
    ax.axvline(0,color=INK,lw=1.1)
    ax.grid(axis='x',color=LINE)
    for i,k in enumerate((8,12,16)):
        for j in (0,1):
            vals=[a['mean_gain'][j]*100 for a in s['partitions'] if a['k']==k]
            yy=i+(-.115 if j==0 else .115)
            col=[GREEN,BLUE][j]
            ax.hlines(yy,min(vals),max(vals),lw=1.3,color=col,alpha=.6)
            ax.scatter(vals,yy+np.linspace(-.055,.055,3),s=58,fc=col,ec='white',lw=.75,
                       label=['目标群频率加权','各群等权'][j] if i==0 else None,marker=['o','s'][j])
    ax.legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(0,1.0),borderaxespad=0)
    ax.set(xlim=(-.11,.72),ylim=(2.45,-.45),yticks=range(3),yticklabels=['8 簇','12 簇','16 簇'])
    ticks=np.arange(-.1,.71,.1)
    ax.set_xticks(ticks,[f'{v:.1f}%' for v in ticks])
    ax.set_xlabel('前推 0.25 对复制法的平均配对 RMSE 降幅（正值表示改善）',labelpad=8)
    export(fig,'05_partition',dest)
    names=['差异基因恢复','变化方向','细胞状态分布','基因协变结构']
    weighted=[off[k]['difference']*w for k,w in zip(['de_score','de_direction','mmd_u','variogram'],[.25,.25,.3,.2])]
    fig,ax=plt.subplots(figsize=(10.3,3.04))
    fig.subplots_adjust(left=.165,right=.973,top=.97,bottom=.265)
    bars=ax.barh(names,weighted,height=.52,color=[BLUE,BLUE,GREEN,BLUE])
    ax.invert_yaxis()
    ax.set_xlim(0,.53)
    ax.grid(axis='x',color=LINE)
    ax.bar_label(bars,[f'+{v:.4f}' for v in weighted],padding=5,fontsize=12)
    ax.set_xlabel('各分项对官方总分差值的加权贡献（分）',labelpad=6)
    export(fig,'06_official',dest)
    direction=load(run/'direction_results.json')
    lookup={(x['arm'],x['seed']):x['within'] for x in direction['records']}
    pairs=[('group','shared'),('matched_group','matched_shared'),('matched_group','matched_pooled')]
    series=[[1-lookup[a,j]/lookup[b,j] for j in f['source_seeds']] for a,b in pairs]
    pair_plot(series,['对共同方向 · 同步长','对共同方向 · 同幅度','对总体方向 · 同幅度'],
              '各群方向相对对照的群内 RMSE 降幅（正值表示各群方向占优）',
              '07_direction',dest,(-.31,.26),[-.3,-.2,-.1,0,.1,.2])
    print('Wrote seven PNG and SVG figure pairs using',font)


if __name__=='__main__':
    main()
