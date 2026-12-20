"""Training-only noise-calibrated forward and bidirectional population maps."""
import numpy as np
from scipy.spatial.distance import cdist,pdist
from scipy.linalg import eigh
from scipy.optimize import minimize
from distribution_map_core import fit_map,predict_map,mmd_loss_gradient,SCALES

ALPHAS=np.array([0.,.125,.25,.5,1.])

def symmetric_objective(flat,PE,PL,E,L,shift,bw,constants):
    W=flat.reshape(PE.shape[1],E.shape[1]);rE=PE@W;rL=PL@W
    a,ga=mmd_loss_gradient(E+shift+rE,L,bw,constants[0])
    b,gb=mmd_loss_gradient(L-shift-rL,E,bw,constants[1])
    penalty=.05*(np.mean(np.sum(rE*rE,axis=1))+np.mean(np.sum(rL*rL,axis=1)))+1e-4*np.sum(W*W)
    gradient=.5*(PE.T@ga-PL.T@gb)+.1*(PE.T@rE/len(E)+PL.T@rL/len(L))+2e-4*W
    return float(.5*(a+b)+penalty),gradient.ravel()

def fit_symmetric(early,late,seed=0):
    early=np.asarray(early,float);late=np.asarray(late,float)
    center=(early.mean(0)+late.mean(0))/2
    scale=np.sqrt(max(float(np.median(pdist(late,'sqeuclidean'))),1e-8))
    E=(early-center)/scale;L=(late-center)/scale;pool=np.vstack([E,L]);rng=np.random.default_rng(seed)
    anchors=pool[np.sort(rng.choice(len(pool),min(32,len(pool)),replace=False))]
    bw=max(float(np.median(pdist(pool,'sqeuclidean'))),1e-8)
    K=np.exp(-cdist(anchors,anchors,'sqeuclidean')/(2*bw));val,vec=eigh(K+1e-3*np.eye(len(anchors)));white=(vec/np.sqrt(val))@vec.T
    PE=np.exp(-cdist(E,anchors,'sqeuclidean')/(2*bw))@white;PL=np.exp(-cdist(L,anchors,'sqeuclidean')/(2*bw))@white
    fm=(PE.mean(0)+PL.mean(0))/2;PE-=fm;PL-=fm;shift=L.mean(0)-E.mean(0)
    constants=[[np.exp(-cdist(T,T,'sqeuclidean')/(2*bw*s)).mean() for s in SCALES] for T in [L,E]]
    args=(PE,PL,E,L,shift,bw,constants);initial=np.zeros(PE.shape[1]*E.shape[1]);initial_loss=symmetric_objective(initial,*args)[0]
    opt=minimize(symmetric_objective,initial,args=args,jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-11,'gtol':1e-7,'maxls':30})
    assert np.isfinite(opt.fun) and opt.fun<=initial_loss+1e-10
    return {'center':center,'scale':scale,'feature_bandwidth_squared':bw,'anchors':anchors,'whitener':white,'feature_mean':fm,'mean_shift':shift,'coef':opt.x.reshape(PE.shape[1],E.shape[1]),'seed':seed,
            'audit':{'success':bool(opt.success),'iterations':int(opt.nit),'message':str(opt.message),'objective_initial':initial_loss,'objective_final':float(opt.fun),'max_abs_gradient':float(np.max(abs(opt.jac)))}}

def raw_fit(E,L,kind,seed):
    return fit_map(E,L,seed) if kind=='noise_guarded' else fit_symmetric(E,L,seed)

def raw_predict(X,fit,alpha,horizon=1.):
    base=predict_map(X,fit,residual=False,horizon=horizon)
    return base+alpha*(predict_map(X,fit,residual=True,horizon=horizon)-base)

def fit_guarded(E,L,kind,seed=0):
    """Choose residual amplitude on inner stage holdouts, bounded by inner nulls.

    All arrays supplied here must be outer-training cells. No outer score enters
    selection. Null guards measure latent displacement, not future accuracy.
    """
    E=np.asarray(E,float);L=np.asarray(L,float);rng=np.random.default_rng(seed)
    full=raw_fit(E,L,kind,seed);records=[];nulls=[];selection=[]
    if min(len(E),len(L))<32:
        alpha=0.;reason='Fewer than32 stage reference cells: residual falls back to zero.'
    else:
        stages=[]
        for X in [E,L]:
            p=rng.permutation(len(X));cut=max(16,int(len(X)*2/3));stages.append((p[:cut],p[cut:]))
        inner=raw_fit(E[stages[0][0]],L[stages[1][0]],kind,seed+10000)
        EV=E[stages[0][1]];LV=L[stages[1][1]]
        bw=max(float(np.median(pdist(LV,'sqeuclidean'))),1e-8)
        for j,X in enumerate([E,L]):
            p=rng.permutation(len(X));q=len(p)//3;A=p[:q];B=p[q:2*q];P=p[2*q:]
            nf=raw_fit(X[A],X[B],kind,seed+20000+j)
            motion=[float(np.mean(np.linalg.norm(raw_predict(X[P],nf,a,horizon=.5)-X[P],axis=1))) for a in ALPHAS]
            ratios=np.asarray(motion)/max(motion[0],1e-12)
            nulls.append({'stage':j,'source_indices':A,'target_indices':B,'probe_indices':P,'ratios':ratios,'converged':nf['audit']['success']})
        for i,a in enumerate(ALPHAS):
            loss=mmd_loss_gradient(raw_predict(EV,inner,a),LV,bw)[0]
            # Both training-only nulls must satisfy the same conservative guard.
            allowed=all(n['ratios'][i]<=1.05 for n in nulls)
            selection.append({'alpha':float(a),'inner_mmd':loss,'null_guard_passed':bool(allowed)})
        base=selection[0]['inner_mmd'];eligible=[r for r in selection if r['null_guard_passed'] and (r['alpha']==0 or r['inner_mmd']<=.95*base)]
        best=min(eligible,key=lambda r:(r['inner_mmd'],r['alpha']));alpha=best['alpha'];reason='Minimum inner checking MMD among null-safe amplitudes, requiring5% gain over inner mean shift.'
        records=[{'stage':j,'train_indices':a,'check_indices':b} for j,(a,b) in enumerate(stages)]
        assert inner['audit']['success'] and all(n['converged'] for n in nulls)
    return {'kind':kind,'fit':full,'alpha':float(alpha),'selection':selection,'inner_splits':records,'nulls':nulls,'reason':reason,'audit':full['audit']}

def predict_guarded(X,head,horizon=1.):
    return raw_predict(X,head['fit'],head['alpha'],horizon)
