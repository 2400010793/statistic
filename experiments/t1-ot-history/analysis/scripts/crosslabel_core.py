"""Pure numerical helpers for cross-label expert diagnostics; no data or API IO."""
import numpy as np
from scipy.spatial.distance import cdist,pdist
from scipy.special import logsumexp
from scipy.linalg import cho_factor,cho_solve

def barycenter(early,late,epsilon,tolerance=1e-8):
 cost=cdist(early,late,'sqeuclidean');K=-cost/epsilon;u=np.zeros(len(early));v=np.zeros(len(late));error=np.inf
 for iteration in range(4000):
  u=-np.log(len(early))-logsumexp(K+v[None,:],axis=1);v=-np.log(len(late))-logsumexp(K+u[:,None],axis=0)
  if iteration%25==0:
   P=np.exp(K+u[:,None]+v[None,:]);error=max(np.max(abs(P.sum(1)-1/len(early))),np.max(abs(P.sum(0)-1/len(late))))
   if error<tolerance:break
 P=np.exp(K+u[:,None]+v[None,:]);assert error<1e-6,error
 return P.T@early/P.sum(0)[:,None],float(error)

def fit_expert(early,late):
 cost=cdist(early,late,'sqeuclidean');eps=.1*np.median(cost[cost>0]);ancestor,err=barycenter(early,late,eps);self_ancestor,selferr=barycenter(late,late,eps)
 raw=late-ancestor;corrected=self_ancestor-ancestor;bw=max(float(np.median(pdist(late,'sqeuclidean'))),1e-8);gram=np.exp(-cdist(late,late,'sqeuclidean')/(2*bw))+.1*np.eye(len(late));chol=cho_factor(gram)
 return {'anchors':late,'ancestor':ancestor,'self_ancestor':self_ancestor,'epsilon':eps,'kernel_bandwidth_squared':bw,'gram':gram,'cap':float(np.quantile(np.linalg.norm(raw,axis=1),.95)),
 'raw_velocity':raw,'corrected_velocity':corrected,'raw_mean':raw.mean(0),'corrected_mean':corrected.mean(0),
 'raw_coef':cho_solve(chol,raw-raw.mean(0)),'corrected_coef':cho_solve(chol,corrected-corrected.mean(0)), 'ot_error':err,'self_ot_error':selferr}

def forecast(source,anchors,gram,bandwidth,cap,mean,coef,horizon=.25):
 pos=source.copy();chol=cho_factor(gram);supports=[]
 for step in range(4):
  k=np.exp(-cdist(pos,anchors,'sqeuclidean')/(2*bandwidth));support=1-np.clip(1-np.sum(k*cho_solve(chol,k.T).T,axis=1),0,1);vel=mean+k@coef;norm=np.linalg.norm(vel,axis=1);vel*=np.minimum(1,cap/np.maximum(norm,1e-12))[:,None];pos+=horizon/4*support[:,None]*vel;supports.append(support)
 return pos,np.mean(supports,axis=0)

def cosine(a,b):return np.sum(a*b,axis=-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-12)
