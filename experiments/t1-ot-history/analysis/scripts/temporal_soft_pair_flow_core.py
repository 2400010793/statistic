"""Time-conditioned ablation; frozen endpoint field defines future continuation."""
import copy
import numpy as np
from sklearn.neural_network import MLPRegressor
from soft_pair_flow_core import coupling,feature_batch as autonomous_batch,predict_flow as autonomous_flow


def feature_batch(pairs,types,center,scale,mode,seed,repeats=4):
    F,Y,mask=autonomous_batch(pairs,types,center,scale,mode,seed,repeats)
    rng=np.random.default_rng(seed);times=[]
    for c in types:
        t=rng.uniform(size=(len(pairs[c]['L']),repeats));t[:,0]=0.;t[:,-1]=1.;times.append(t.ravel())
    return np.column_stack([F,2*np.concatenate(times)-1]).astype(np.float32),Y,mask


def fit_flow(template,pairs,mode,seed,progress=None):
    Fv,Yv,mv=feature_batch(pairs,template['types'],template['center'],template['scale'],mode,seed+100000,16);Fv=Fv[~mv];Yv=Yv[~mv]
    net=MLPRegressor(hidden_layer_sizes=(64,64),activation='tanh',solver='adam',alpha=.001,batch_size=256,
                     learning_rate_init=.001,max_iter=1,random_state=seed,shuffle=True)
    best=np.inf;best_epoch=0;history=[]
    for epoch in range(120):
        F,Y,mask=feature_batch(pairs,template['types'],template['center'],template['scale'],mode,seed+epoch*101)
        net.partial_fit(F[mask],Y[mask]);loss=float(np.mean((net.predict(Fv)-Yv)**2));history.append(loss)
        if loss<best-1e-6:best=loss;best_epoch=epoch+1;best_net=copy.deepcopy(net)
        if progress and (epoch+1)%30==0:progress({'method':mode,'epoch':epoch+1,'derived_validation_mse':loss})
        if epoch+1-best_epoch>=20:break
    model={k:template[k] for k in ['center','scale','caps','types','pca_components']};model.update(network=best_net,time_conditioned=True)
    return model,{'mode':mode,'seed':seed,'best_epoch':best_epoch,'epochs':len(history),'derived_validation_mse':history,
                  'note':'Training-derived validation, not independent prediction test. Future uses t=1 endpoint field; no evidence validates continued velocity beyond the observed interval.'}


def predict_flow(model,z,celltype,horizon=1.,start_time=0.):
    if not model.get('time_conditioned',False):return autonomous_flow(model,z,celltype,horizon)
    pos=z.copy();steps=int(round(16*horizon));oh=np.zeros((len(z),len(model['types'])));oh[:,model['types'].index(celltype)]=1
    for step in range(steps):
        t=min(1.,start_time+step*horizon/steps)
        f=np.concatenate([(pos-model['center'])/model['scale'],oh,np.full((len(z),1),2*t-1)],axis=1).astype(np.float32)
        velocity=model['network'].predict(f)*model['scale'];norm=np.linalg.norm(velocity,axis=1)
        velocity*=np.minimum(1.,model['caps'][celltype]/np.maximum(norm,1e-12))[:,None];pos+=horizon/steps*velocity
    return pos
