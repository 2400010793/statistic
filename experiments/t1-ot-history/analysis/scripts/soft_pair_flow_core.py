"""Controlled autonomous flow-matching ablation with soft OT pair sampling.

Not a reproduction of scFM: time is sampled for interpolation but not supplied
to the velocity field, matching the existing autonomous model and avoiding a
new time-extrapolation rule. No bidirectional/learned-encoder components.
"""
import copy
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.neural_network import MLPRegressor


def coupling(E,L):
    cost=cdist(E,L,'sqeuclidean');epsilon=.1*np.median(cost[cost>0]);K=-cost/epsilon
    u=np.zeros(len(E));v=np.zeros(len(L))
    for iteration in range(2000):
        u=-np.log(len(E))-logsumexp(K+v[None,:],axis=1)
        v=-np.log(len(L))-logsumexp(K+u[:,None],axis=0)
        if iteration%25==0:
            P=np.exp(K+u[:,None]+v[None,:])
            error=max(np.max(abs(P.sum(1)-1/len(E))),np.max(abs(P.sum(0)-1/len(L))))
            if error<1e-6:break
    P=np.exp(K+u[:,None]+v[None,:]);assert error<1e-5
    conditional=P/P.sum(0)[None,:];ancestor=conditional.T@E
    return {'E':E,'L':L,'P':P,'conditional':conditional,'ancestor':ancestor,'epsilon':float(epsilon),'marginal_error':float(error)}


def feature_batch(pairs,types,center,scale,mode,seed,repeats=4):
    # Independent RNG streams keep interpolation times identical across both arms.
    rt=np.random.default_rng(seed);rp=np.random.default_rng(seed+700000)
    feats=[];targets=[];masks=[]
    for k,c in enumerate(types):
        pair=pairs[c];L=pair['L'];E=pair['E'];n=len(L)
        times=rt.uniform(size=(n,repeats));times[:,0]=0.;times[:,-1]=1.
        draws=np.stack([rp.choice(len(E),size=repeats,p=pair['conditional'][:,j]) for j in range(n)])
        initial=E[draws] if mode=='soft_pairs' else np.repeat(pair['ancestor'][:,None,:],repeats,axis=1)
        velocity=L[:,None,:]-initial;points=initial+times[:,:,None]*velocity
        onehot=np.zeros((n*repeats,len(types)));onehot[:,k]=1
        feats.append(np.concatenate([(points.reshape(-1,E.shape[1])-center)/scale,onehot],axis=1).astype(np.float32))
        targets.append((velocity/scale).reshape(-1,E.shape[1]).astype(np.float32))
        masks.append(np.repeat(~pair['validation_anchor'],repeats))
    return np.concatenate(feats),np.concatenate(targets),np.concatenate(masks)


def fit_flow(template,pairs,mode,seed,progress=None):
    Fv,Yv,maskv=feature_batch(pairs,template['types'],template['center'],template['scale'],mode,seed+100000,repeats=16)
    Fv=Fv[~maskv];Yv=Yv[~maskv]
    net=MLPRegressor(hidden_layer_sizes=(64,64),activation='tanh',solver='adam',alpha=.001,batch_size=256,
                     learning_rate_init=.001,max_iter=1,random_state=seed,shuffle=True)
    best=np.inf;best_epoch=0;history=[]
    for epoch in range(120):
        F,Y,mask=feature_batch(pairs,template['types'],template['center'],template['scale'],mode,seed+epoch*101)
        net.partial_fit(F[mask],Y[mask]);loss=float(np.mean((net.predict(Fv)-Yv)**2));history.append(loss)
        if loss<best-1e-6:best=loss;best_epoch=epoch+1;best_net=copy.deepcopy(net)
        if progress and (epoch+1)%30==0:progress({'method':mode,'epoch':epoch+1,'derived_validation_mse':loss})
        if epoch+1-best_epoch>=20:break
    model={k:template[k] for k in ['center','scale','caps','types','pca_components']};model['network']=best_net
    return model,{'mode':mode,'seed':seed,'best_epoch':best_epoch,'epochs':len(history),'derived_validation_mse':history,
                  'note':'Stopping check uses held training late anchors and a coupling built on the outer-training pool; not an independent biological or future validation.'}


def predict_flow(model,z,celltype,horizon=1.):
    pos=z.copy();steps=int(round(16*horizon));onehot=np.zeros((len(z),len(model['types'])));onehot[:,model['types'].index(celltype)]=1
    for _ in range(steps):
        f=np.concatenate([(pos-model['center'])/model['scale'],onehot],axis=1).astype(np.float32)
        velocity=model['network'].predict(f)*model['scale'];norm=np.linalg.norm(velocity,axis=1)
        velocity*=np.minimum(1.,model['caps'][celltype]/np.maximum(norm,1e-12))[:,None]
        pos+=horizon/steps*velocity
    return pos
