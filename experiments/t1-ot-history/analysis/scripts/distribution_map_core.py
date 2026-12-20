"""Unpaired MMD-trained nonlinear residual map; no OT correspondences or velocity targets.

This is an original small kernel model, not a reproduction of scDFM/flow matching.
"""
import numpy as np
from scipy.spatial.distance import cdist,pdist
from scipy.linalg import eigh
from scipy.optimize import minimize

SCALES=np.array([.25,.5,1.,2.,4.])
MOTION_REG=.1
COEF_REG=1e-4


def mmd_loss_gradient(pred,target,bandwidth,target_constant=None):
    """Biased MMD squared, averaged across five Gaussian kernels, exact gradient."""
    n,m=len(pred),len(target)
    xx=cdist(pred,pred,'sqeuclidean');xy=cdist(pred,target,'sqeuclidean')
    if target_constant is None:
        yy=cdist(target,target,'sqeuclidean')
        target_constant=[np.exp(-yy/(2*bandwidth*s)).mean() for s in SCALES]
    value=0.;gradient=np.zeros_like(pred)
    for scale,constant in zip(SCALES,target_constant):
        h=bandwidth*scale;kxx=np.exp(-xx/(2*h));kxy=np.exp(-xy/(2*h))
        value+=kxx.mean()+constant-2*kxy.mean()
        gradient+=-2/(n*n*h)*(kxx.sum(1)[:,None]*pred-kxx@pred)
        gradient+=2/(n*m*h)*(kxy.sum(1)[:,None]*pred-kxy@target)
    return float(value/len(SCALES)),gradient/len(SCALES)


def objective(flat,features,source,target,mean_shift,bandwidth,target_constant):
    coef=flat.reshape(features.shape[1],source.shape[1]);residual=features@coef
    pred=source+mean_shift+residual
    mmd,grad=mmd_loss_gradient(pred,target,bandwidth,target_constant)
    penalty=MOTION_REG*np.mean(np.sum(residual**2,axis=1))+COEF_REG*np.sum(coef**2)
    grad_coef=features.T@grad+2*MOTION_REG/len(source)*features.T@residual+2*COEF_REG*coef
    return float(mmd+penalty),grad_coef.ravel()


def fit_map(early,late,seed=0):
    """Fit a type-specific one-stage map with32 fixed Nystrom RBF features."""
    early=np.asarray(early,dtype=float);late=np.asarray(late,dtype=float)
    scale=np.sqrt(max(float(np.median(pdist(late,'sqeuclidean'))),1e-8))
    center=early.mean(0);E=(early-center)/scale;L=(late-center)/scale
    rng=np.random.default_rng(seed);anchor_positions=np.sort(rng.choice(len(E),min(32,len(E)),replace=False));anchors=E[anchor_positions]
    feature_bw=max(float(np.median(pdist(E,'sqeuclidean'))),1e-8)
    Kaa=np.exp(-cdist(anchors,anchors,'sqeuclidean')/(2*feature_bw));vals,vec=eigh(Kaa+1e-3*np.eye(len(anchors)));whitener=(vec/np.sqrt(vals))@vec.T
    Phi=np.exp(-cdist(E,anchors,'sqeuclidean')/(2*feature_bw))@whitener;feature_mean=Phi.mean(0);Phi-=feature_mean
    shift=L.mean(0)-E.mean(0);bw=max(float(np.median(pdist(L,'sqeuclidean'))),1e-8)
    yy=cdist(L,L,'sqeuclidean');constant=[np.exp(-yy/(2*bw*s)).mean() for s in SCALES]
    args=(Phi,E,L,shift,bw,constant);initial=np.zeros(Phi.shape[1]*E.shape[1]);initial_loss=objective(initial,*args)[0]
    result=minimize(objective,initial,args=args,jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-11,'gtol':1e-7,'maxls':30})
    assert np.isfinite(result.fun) and result.fun<=initial_loss+1e-10
    coef=result.x.reshape(Phi.shape[1],E.shape[1]);pred=E+shift+Phi@coef
    assert np.allclose(pred.mean(0),L.mean(0),atol=1e-10)
    audit={'success':bool(result.success),'message':str(result.message),'iterations':int(result.nit),'objective_initial':initial_loss,'objective_final':float(result.fun),'train_mmd_before':mmd_loss_gradient(E+shift,L,bw,constant)[0],'train_mmd_after':mmd_loss_gradient(pred,L,bw,constant)[0],'max_abs_gradient':float(np.max(abs(result.jac))),'mean_target_error':float(np.linalg.norm(pred.mean(0)-L.mean(0))),'normalized_mean_residual_norm':float(np.linalg.norm(Phi@coef,axis=1).mean())}
    return {'center':center,'scale':scale,'feature_bandwidth_squared':feature_bw,'anchors':anchors,'anchor_positions':anchor_positions,'whitener':whitener,'feature_mean':feature_mean,'mean_shift':shift,'coef':coef,'seed':seed,'audit':audit}


def predict_map(points,fit,residual=True,horizon=1.):
    z=(np.asarray(points,dtype=float)-fit['center'])/fit['scale']
    drift=np.broadcast_to(fit['mean_shift'],z.shape).copy()
    if residual:
        features=np.exp(-cdist(z,fit['anchors'],'sqeuclidean')/(2*fit['feature_bandwidth_squared']))@fit['whitener']-fit['feature_mean']
        drift+=features@fit['coef']
    # horizon<1 is an explicitly assumed fraction of a learned one-stage map;
    # it is not a learned continuous-time ODE or a validated future trajectory.
    return np.asarray(points,dtype=float)+horizon*fit['scale']*drift
