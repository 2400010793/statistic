"""Camera-ready, local figures only. Input is aggregate JSON. Does not require the h5ad files."""
import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FuncFormatter
from verify import check

HERE=Path(__file__).resolve().parent
NAVY='#152F46'
GREY='#526879'
TEAL='#007565'
OCHRE='#B24B25'
BLUE='#365F9B'
GRID='#D5DFE4'
FAINT='#EDF3F4'
AVAILABLE={f.name for f in fm.fontManager.ttflist}
font=next((f for f in ('PingFang SC','Noto Sans CJK SC','Microsoft YaHei','Source Han Sans SC',
              'Arial Unicode MS','Heiti SC','SimHei') if f in AVAILABLE),None)
if not font:raise SystemExit('A CJK font is needed, e.g. Noto Sans CJK SC.')
mpl.rcParams.update({'font.family':font,'font.size':13,'text.color':NAVY,'axes.labelcolor':NAVY,
    'xtick.color':GREY,'ytick.color':NAVY,'axes.unicode_minus':False,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,
    'ytick.major.size':0,'svg.fonttype':'path','svg.hashsalt':'T1-clock-20261215','axes.axisbelow':True})


def export(fig,dest,name):
    for ext in ('png','svg'):
        meta={'metadata':{'Date':None}} if ext=='svg' else {}
        fig.savefig(dest/(name+'.'+ext),dpi=216,facecolor='white',**meta)
    plt.close(fig)


def sheet(title,sub,footer,h=5.1):
    fig=plt.figure(figsize=(11.8,h))
    fig.text(.03,1-.22/h,title,fontsize=20.5,weight=600,va='top')
    fig.text(.03,1-.70/h,sub,fontsize=12.3,color=GREY,va='top')
    fig.text(.03,.13/h,footer,fontsize=11.1,color=GREY,va='bottom')
    return fig


def row_axis(ax,labels,domain,xticks):
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlim=domain,xticks=xticks,ylim=(len(labels)-.46,-.54))
    ax.grid(axis='x',lw=.8,c=GRID)
    ax.tick_params(axis='y',pad=11,labelsize=13.5)
    ax.tick_params(axis='x',pad=4,labelsize=11.4)


def tag(ax,k,value,color=GREY,x=1.028):
    ax.text(x,k,value,va='center',ha='left',transform=ax.get_yaxis_transform(),c=color,fontsize=14,weight=600)


def plot_auc(r,s,dest):
    fig=sheet('能分清前两天，分数却很难沿用到下一天',
        'AUC 衡量随机取两个阶段各一个细胞时，较晚细胞得分更高的概率。平分计一半。',
        '实心菱形为主划分，空心圆为另四次细胞划分。最后一行用到了 E10.5 的训练部分，只检查两天能否区分。')
    ax=fig.add_axes([.267,.194,.566,.547])
    row_axis(ax,['早期留出    E8.5 与 E9.5','直接迁移    E9.5 与 E10.5','重新拟合    E9.5 与 E10.5'],(.34,1.02),[.4,.5,.6,.7,.8,.9,1])
    ax.axvline(.5,c=GREY,lw=1.4,ls=(0,(3,3)))
    ax.text(.5,-.56,'随机 0.5',va='bottom',ha='center',fontsize=11.2,c=GREY)
    rows=[a for a in s['cases'] if a['mode']=='split']
    for i,(key,alt,col) in enumerate([('early','auc_early',BLUE),('transfer','transfer',OCHRE),
                                     ('refit_target_diagnostic','refit',TEAL)]):
        val=r['auc']['gene'][key]['auc']
        rng=[entry[alt] for entry in rows]
        ax.plot([.5,val],[i,i],color=col,lw=2.4)
        ax.scatter(rng,i+np.array([-.22,-.115,.115,.22]),s=31,marker='o',facecolor='white',
                   edgecolor=col,lw=1.35,zorder=3)
        ax.scatter([val],[i],c=col,marker='D',s=77,zorder=4)
        tag(ax,i,f'{val:.3f}',col)
    export(fig,dest,'01_auc')


def plot_compare(c,dest):
    fig=sheet('按群趋势选，分布距离更小，协方差误差更大',
        '同一批 4,000 个 E9.5 候选两两配对，每对留一个。两项误差均越小越好。圆点代表候选池，菱形代表均值。',
        'E10.5 主划分，12 批候选可重叠。两项指标使用固定早期 PCA20，左侧为高斯核 MMD²，右侧为相对 Frobenius 误差。',5.2)
    arms=c['cases'][0]['arms']
    keys=['random','clock','coarse']
    items=[(.184,'mmd2','MMD²',(.069,.086),[.07,.075,.08,.085],TEAL),
           (.618,'cov_rel','协方差误差',(.775,.93),[.78,.82,.86,.90],OCHRE)]
    for j,(left,metric,title,xlim,ticks,col) in enumerate(items):
        ax=fig.add_axes([left,.19,.27,.52])
        row_axis(ax,['随机复制','逐细胞分期','12 群趋势'] if j==0 else ['']*3,xlim,ticks)
        ax.set_title(title,fontsize=14.4,loc='left',color=col,pad=6,weight=600)
        ax.axvline(arms['random'][metric],lw=1.35,c=GREY,ls=(0,(3,3)))
        for i,label in enumerate(keys):
            v=arms[label]
            pts=v[metric+'_by_pool']
            ink=GREY if i==0 else col
            ax.scatter(pts,i+np.linspace(-.185,.185,12),s=20,alpha=.48,c=ink,zorder=2)
            ax.scatter(v[metric],i,marker='D',c=ink,s=80,edgecolors='white',linewidths=.85,zorder=4)
            tag(ax,i,f'{v[metric]:.5f}' if j==0 else f'{v[metric]:.4f}',ink,x=1.025)
    export(fig,dest,'02_cost')


def plot_shuffle(m,pair,dest):
    c=m['conditional'];pct=c['share_retained']*100
    fig=sheet(f'群内随机重抽，仍保留 {pct:.1f}% 的距离降幅',
        f"固定各群细胞数后在群内重抽。再固定原配对和各群对之间的胜场时，保留 {pair['cases'][0]['retained']:.1%} 的降幅。",
        '横轴为 MMD²，越小越好。前三行为条件期望，末行为逐细胞实际选样。两个比例均相对首行计算，按 12 批均值之差取比。',5.58)
    ax=fig.add_axes([.278,.18,.554,.61])
    row_axis(ax,['每对随机取一个','仅固定各群数量','固定原配对和群间胜场','每对取分期高分细胞'],(.0755,.0838),[.076,.078,.080,.082])
    for i,(key,col) in enumerate(zip(('coin','counts_only','mmd_u','later'),(GREY,TEAL,TEAL,BLUE))):
        source=pair['cases'][0] if key=='mmd_u' else c
        pts=[row[key] for row in source['records']]
        mu=source['means'][key]
        ax.scatter(pts,i+np.linspace(-.19,.19,12),c=col,alpha=.45,s=26)
        ax.scatter(mu,i,marker='D',s=95,c=col,edgecolors='white',linewidths=.85,zorder=5)
        tag(ax,i,f'{mu:.5f}',col)
    export(fig,dest,'03_counts_control')


def plot_cap(t,dest):
    b=t['coverage']
    pct=b['target_frequency']*100
    fig=sheet('即使每次都优先选这群细胞，数量也不够',
        f'第 0 群在 E10.5 留出集中占 {pct:.2f}%，其中 96.5% 标为 Blood。下图换算为每 2,000 行中的细胞数。',
        '前四行为 12 批的均值。72 是 5,057 个留出来源中的全部第 0 群细胞。允许重复抽取或生成新细胞时，上限会改变。',5.85)
    ax=fig.add_axes([.272,.16,.657,.625])
    labels=['12 群趋势','逐细胞分期','随机复制','每对尽量选第 0 群','解除配对，仍不重复','目标比例折算']
    row_axis(ax,labels,(0,357),[0,50,100,150,200,250,300,350])
    counts=[np.mean(b['actual_counts'][s]) for s in ('coarse','clock','random')]
    counts.extend([np.mean(b['real_pool_upper']),b['source_cluster_n'],b['target_frequency']*2000])
    cols=[OCHRE,BLUE,GREY,TEAL,TEAL,NAVY]
    for i,(x,col) in enumerate(zip(counts,cols)):
        ax.barh(i,x,.48,color=col)
        ax.text(x+4,i,(f'{x:.1f}' if i!=4 else f'{x:.0f}'),ha='left',va='center',c=col,weight=600,fontsize=13)
    export(fig,dest,'04_capacity')


def plot_split(c,dest):
    fig=sheet('五次划分中，按群选都让两项误差向相反方向变化',
        '相对同批随机复制。空心圆为逐细胞分期，实心菱形为 12 群趋势。标注为 12 群趋势的配对平均变化。',
        '每次重新切分相同三天的细胞，并重建早期表示和模型。五个结果只反映同一时段内的划分敏感性。',5.65)
    for j,(key,title,col) in enumerate([('relative_drop','MMD² 降幅',TEAL),('cov_cost','协方差误差增幅',OCHRE)]):
        ax=fig.add_axes([.139+.456*j,.175,.29,.56])
        row_axis(ax,['主划分','划分 1','划分 2','划分 3','划分 4'] if j==0 else ['']*5,
                 (0,18),[0,4,8,12,16])
        ax.set_title(title,fontsize=14.1,weight=600,color=col,pad=4,loc='left')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.0f}%'))
        for i,v in enumerate(c['cases']):
            a,b=[100*v['arms'][arm][key] for arm in ('clock','coarse')]
            ax.plot([a,b],[i,i],lw=2,c=col,alpha=.65)
            ax.scatter(a,i,s=52,edgecolor=col,facecolor='white',lw=1.65,zorder=3)
            ax.scatter(b,i,s=58,c=col,marker='D',zorder=4)
            tag(ax,i,f'{b:.2f}%',col)
    export(fig,dest,'05_five_splits')


def plot_null(c,t,r,dest):
    fig=sheet('日期标签打乱后，有些方向碰巧也能降低分布距离',
        '每个圆点对应一次日期标签置乱。红色菱形使用真实日期。纵轴越低越好，横轴越靠右越好。',
        '全体留出来源的边际权重，使用含对角项的 MMD² V 和总体协方差。置乱用作参照，次数比例仅描述本次数据。',5.65)
    ref=c['scramble']
    null=t['nulls']['shuffled_labels']
    b=r['population']['all_rows']['random']
    panels=[('逐细胞分期',np.array([d['mmd_drop'] for d in ref['records']]),np.array([d['cov_cost'] for d in ref['records']]),
              ref['unshuffled_mmd_drop'],ref['unshuffled_cov_cost'],ref['matched_or_better']),
            ('12 群趋势',1-np.array(null['mmd_v'])/b['mmd_v'],np.array(null['cov_rel'])/b['population_covariance_rel']-1,
              1-null['original_mmd_v']/b['mmd_v'],null['original_cov_rel']/b['population_covariance_rel']-1,null['at_least_mmd'])]
    rng=np.array([[min(d[i].min() for d in panels)*100,max(d[i].max() for d in panels)*100] for i in (1,2)])
    for j,(title,x,y,xx,yy,count) in enumerate(panels):
        ax=fig.add_axes([.101+j*.474,.23,.366,.514])
        ax.grid(c=GRID,lw=.65)
        ax.axvline(0,c=GREY,lw=.9)
        ax.axhline(0,c=GREY,lw=.9)
        ax.scatter(x*100,y*100,c=BLUE,alpha=.4,s=15,lw=0,zorder=3)
        ax.scatter(xx*100,yy*100,c=OCHRE,s=92,marker='D',edgecolor='white',lw=1,zorder=4)
        ax.set_xlim(*[np.floor(rng[0,0]/10)*10-2,np.ceil(rng[0,1]/10)*10+2])
        ax.set_ylim(*[np.floor(rng[1,0]/10)*10-1,np.ceil(rng[1,1]/10)*10+1])
        ax.tick_params(axis='both',labelsize=10.5)
        ax.set_title(f'{title}   {count}/256 次降幅不低于原方法',fontsize=12.2,pad=12,loc='left',weight=600)
        ax.set_xlabel('MMD² 降幅（%）',fontsize=12.1)
        if j==0:ax.set_ylabel('协方差误差增幅（%）',fontsize=12.1)
    export(fig,dest,'06_scrambled_dates')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'run_001')
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    check(a.input)
    dest=a.output
    dest.mkdir(parents=True,exist_ok=True)
    r,s,m,c,t=(json.loads((a.input/(name+'.json')).read_text(encoding='utf-8')) for name in
               ['results','sensitivity','mechanism','coarse','stress'])
    plot_auc(r,s,dest)
    plot_compare(c,dest)
    plot_shuffle(m,json.loads((a.input/'pair_check.json').read_text(encoding='utf-8')),dest)
    plot_cap(t,dest)
    plot_split(c,dest)
    plot_null(c,t,r,dest)
    print('Saved six figures in PNG and SVG with',font)


if __name__=='__main__':main()
