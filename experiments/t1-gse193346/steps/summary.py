"""Recheck paired rows and score anchors; regenerate all summary tables from stored batch records."""
import numpy as np,pandas as pd,sys,json
from pathlib import Path
P=Path(__file__).resolve().parent
labels={'copy':'直接复制','once':'单次交叉 α','decay':'逐日衰减 α+α²','twice':'相同增量两次 2α','one':'各群统一一步 1','linear':'各群按原速两步 2','cap10':'上限 0.10','cap25':'上限 0.25','cap40':'上限 0.40','cap100':'上限 1.00','uncapped':'取消上限、保留非负','signed':'允许负值、上限 0.5','ols':'普通回归 α','ols_decay':'普通回归 α+α²','ols_twice':'普通回归 2α','avg':'100 次交叉平均 α','avg_decay':'100 次平均 α+α²','avg_twice':'100 次平均 2α'}
for i in range(1,12):labels['seed%02d'%i]='单次交叉 种子'+str(20261122+i)
raw=['des','dcs','mmd','css']; sk=[i+'_skill'for i in raw]
w=np.array([.25,.25,.30,.20])
def read_set(label):
    directory={'main':'draws','random':'check_random','equal':'check_equal'}[label]
    arc={'main':'archive','random':'archive_random','equal':'archive_equal'}[label]
    rows=[]
    for d in range(1,13):
        file=f'{d:02d}.csv'
        x=pd.read_csv(P/directory/file)
        prev=pd.read_csv(P/arc/file).query("policy=='base'").set_index('predictor')
        if label!='main':
            x=x[x.predictor!='ceiling'].rename(columns={'predictor':'method'})
            assert x.invalid_anchors.isna().all()
        assert x.draw.eq(d).all() and x.method.is_unique
        assert set(x.method)==(set(labels)if label=='main'else {k for k in labels if not k.startswith('seed')and k not in ['cap100','uncapped']})
        m=x.set_index('method')
        for k in ['sources','zero_hash','score_half','ceiling_half','up','dn']:
            assert m[k].nunique()==1 and m[k].iloc[0]==prev.loc['copy',k]
        if label=='main':assert m.loc[['once','cap100','uncapped'],'prediction'].nunique()==1
        assert m['total']['copy']==50
        assert np.isfinite(m[raw+sk+['total','rmse_full']].values).all()
        for key in ('copy','once'):
            np.testing.assert_allclose(m.loc[key,sk+raw+['total','rmse_full']].values.astype(float),prev.loc['copy' if key=='copy' else 'damped',sk+raw+['total','rmse_full']].values.astype(float),atol=1e-8,rtol=0)
        # Independently transform four scores against the original baseline and split-half ceiling.
        lo=prev.loc['copy',raw].to_numpy(float);hi=prev.loc['ceiling',raw].to_numpy(float)
        assert ((hi-lo)*np.array([1,1,-1,-1])>0).all()
        ratio=(m[raw].to_numpy(float)-lo)/(hi-lo)
        skill=100/np.maximum(1,2-ratio)
        np.testing.assert_allclose(skill,m[sk].to_numpy(float),atol=1e-7,rtol=0)
        np.testing.assert_allclose(skill@w,m['total'].to_numpy(float),atol=1e-7,rtol=0)
        rows.append(x)
    out=pd.concat(rows,ignore_index=True)
    out.insert(0,'sample',label);out.insert(3,'name',out.method.map(labels))
    return out
def save(df,out,f):df.to_csv(out/f,index=False,encoding='utf-8-sig',float_format='%.11g')
def export(out,partial=False):
    out.mkdir(exist_ok=True,parents=True)
    by=[];cross=[];joined=[]
    for name in (['main']if partial else ['main','random','equal']):
        d=read_set(name);joined.append(d)
        groups={k:dd.set_index('draw').sort_index()for k,dd in d.groupby('method',sort=False)}
        for k,x in groups.items():
            vals=x.total; base=groups['once']
            delta=vals-base.total
            by.append(dict(sample=name,method=k,方案=labels[k],**dict(zip(['DES','DCS','MMD','CSS'],x[sk].mean().values)),总分=vals.mean(),总分中位数=vals.median(),总分最小=vals.min(),总分最大=vals.max(),胜复制批数=(vals>50).sum(),相对原方案均值差=delta.mean(),配对差中位数=delta.median(),胜原方案批数=(delta>0).sum(),平原方案批数=(delta==0).sum(),均值RMSE=x.rmse_full.mean(),**{p+'_raw':x[p].mean()for p in raw}))
            for ref in ['copy','once','ols','avg','one','cap25','decay']:
                if k==ref:continue
                b=groups[ref]; dd=vals-b.total;ds=x[sk]-b[sk];con=ds.mean().to_numpy()*w
                np.testing.assert_allclose(con.sum(),dd.mean(),atol=1e-9)
                cross.append(dict(sample=name,method=k,reference=ref,比较=labels[k]+' 减 '+labels[ref],分差均值=dd.mean(),分差中位数=dd.median(),分差最小=dd.min(),分差最大=dd.max(),总分胜=(dd>0).sum(),总分平=(dd==0).sum(),总分负=(dd<0).sum(),**{n+s:v for j,n in enumerate(['DES','DCS','MMD','CSS']) for s,v in [('分差',ds.mean().iloc[j]),('贡献',con[j]),('胜',(ds.iloc[:,j]>1e-9).sum()),('平',(ds.iloc[:,j].abs()<=1e-9).sum())]}))
    tall=pd.concat(joined,ignore_index=True);av=pd.DataFrame(by);pair=pd.DataFrame(cross)
    save(av,out,'01_四项均分.csv');save(pair,out,'02_同批差值与贡献.csv');save(tall,out,'03_逐批四项原始值与换算分.csv')
    g=pd.read_csv(P/'group_steps.csv')
    gain=pd.read_csv(P/'gain_checks.csv')
    assert (g['ols_raw']<0).sum()==10 and (g['split_raw']<0).sum()==1
    assert g['split_raw'].max()<.50
    assert np.allclose(g['once'],g['split_raw'].clip(0,.5))
    assert np.allclose(g['ols'],g['ols_raw'].clip(0,.5))
    assert np.allclose(g['avg'],pd.read_csv(P/'repeats.csv').groupby('group').clipped.mean())
    spec=g[['group','n14','n15','n16','quota','ols_raw','ols','split_raw','once','avg','split_sd']].copy()
    spec.columns=['群','E14.5','E15.5','E16.5','每批名额','普通回归原值','普通回归截断后','交叉原值','交叉截断后','100次交叉平均','100次标准差']
    save(spec,out,'04_分群系数.csv')
    gain.insert(1,'方法',gain.key.map(labels));save(gain,out,'05_限制与幅度.csv')
    for label,z in av.groupby('sample',sort=False):
        print(label);print(z[['method','DES','DCS','MMD','CSS','总分','总分中位数','胜复制批数','相对原方案均值差','胜原方案批数','均值RMSE']].round(5).to_string(index=False))
    print('passed',len(tall),'rows;',len(av),'means;',len(pair),'paired summaries')
if __name__=='__main__':export(Path(sys.argv[1]),'--main' in sys.argv)
