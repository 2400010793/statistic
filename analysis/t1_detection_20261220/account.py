from aligned import *
from common import project,assign
def analyse(data):
    m=dict(np.load(ROOT/'runB'/'early.npz',allow_pickle=False));verify(ROOT/'runB')
    tab=[];groups=[];hist=[]
    for i,st in enumerate(['E8.5','E9.5','E10.5']):
        x,ct,g=stage(data,st);x.eliminate_zeros();assert np.array_equal(g,m['genes'])
        cl=m['cluster_g'+str(i+8)] if i<2 else assign(project(x,m['pm'],m['pc']),m['cluster_centers'])
        n=np.diff(x.indptr);a=np.bincount(cl);b=np.bincount(cl,weights=n)/a
        tab.append((a/len(n),b))
        assert a.min()>0
        groups.append(dict(stage=st,group='all',num=len(n),share=1,mean=n.mean(),sd=n.std()))
        hist.extend(dict(stage=st,start=500*k,count=t)for k,t in enumerate(np.histogram(n,bins=np.arange(0,33001,500))[0]))
        groups.extend(dict(stage=st,group=j,num=a[j],share=a[j]/len(n),mean=b[j],sd=n[cl==j].std()) for j in range(12))
        print(st,a,n.mean(),n.std(),flush=True);del x
    (p,u),(q,v)=tab[1:]
    between=(q-p)*(u+v)/2;within=(v-u)*(p+q)/2
    assert abs(q@v-p@u-sum(between+within))<1e-8
    savecsv(ROOT/'stages.csv',groups);savecsv(ROOT/'hist.csv',hist)
    savecsv(ROOT/'breakdown.csv',[dict(group=j,share9=p[j],share10=q[j],detection9=u[j],detection10=v[j],composition=between[j],within=within[j])for j in range(12)])
    print(sum(between),sum(within),sum(v<u))
if __name__=='__main__':
    with threadpool_limits(limits=1):analyse(Path(sys.argv[1]))
