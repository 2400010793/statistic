"""Conditional overlap-weighted joint OT; all competing observed labels enter boundary weights."""
import numpy as np
from scipy.spatial.distance import cdist,pdist
from scipy.special import logsumexp
from scipy.linalg import cho_factor,cho_solve

def weighted_transport(early,late,a,b,epsilon):
 K=-cdist(early,late,'sqeuclidean')/epsilon;u=np.zeros(len(a));v=np.zeros(len(b));error=np.inf
 for iteration in range(4000):
  u=np.log(a)-logsumexp(K+v[None,:],axis=1);v=np.log(b)-logsumexp(K+u[:,None],axis=0)
  if iteration%25==0:
   P=np.exp(K+u[:,None]+v[None,:]);error=max(np.max(abs(P.sum(1)-a)),np.max(abs(P.sum(0)-b)))
   if error<1e-8:break
 P=np.exp(K+u[:,None]+v[None,:]);assert error<1e-6,error
 return P,P.T@early/P.sum(0)[:,None],float(error)

def fit_weighted_family(Zearly,Zlate,early_ids,late_ids,late_labels,children,seed,early_prior,late_prior):
 early_ids=early_ids[early_prior[early_ids]>0];late_ids=late_ids[late_prior[late_ids]>0];rng=np.random.default_rng(seed);eidx=np.sort(rng.choice(early_ids,min(512,len(early_ids)),replace=False));parts=[];weights=[];total=float(late_prior[late_ids].sum())
 for c in children:
  ids=late_ids[late_labels[late_ids]==c];assert len(ids)>1;chosen=np.sort(rng.choice(ids,min(256,len(ids)),replace=False));parts.append(chosen);weights.append(late_prior[chosen]/late_prior[chosen].sum()*(late_prior[ids].sum()/total))
 lidx=np.concatenate(parts);b=np.concatenate(weights);assert np.isclose(b.sum(),1);a=early_prior[eidx]/early_prior[eidx].sum();E=Zearly[eidx];L=Zlate[lidx];cost=cdist(E,L,'sqeuclidean');epsilon=.1*np.median(cost[cost>0]);cross,ancestor,error=weighted_transport(E,L,a,b,epsilon);selfplan,selfancestor,selferror=weighted_transport(L,L,b,b,epsilon);velocity=selfancestor-ancestor;heads={}
 for c in children:
  mask=late_labels[lidx]==c;anchors=L[mask];vel=velocity[mask];mean=vel.mean(0);bw=max(float(np.median(pdist(anchors,'sqeuclidean'))),1e-8);gram=np.exp(-cdist(anchors,anchors,'sqeuclidean')/(2*bw))+.1*np.eye(len(anchors));coef=cho_solve(cho_factor(gram),vel-mean)
  heads[c]={'anchors':anchors,'gram':gram,'kernel_bandwidth_squared':bw,'cap':float(np.quantile(np.linalg.norm(vel,axis=1),.95)),'corrected_mean':mean,'corrected_coef':coef,'velocity':vel,'late_indices':lidx[mask]}
 weighted_mean=velocity.T@b;expected=L.T@b-E.T@a;mean_error=float(np.linalg.norm(weighted_mean-expected));assert mean_error<1e-3
 return {'early_indices':eidx,'late_indices':lidx,'early_marginals':a,'late_marginals':b,'cross_plan':cross,'self_plan':selfplan,'cross_ancestor':ancestor,'self_ancestor':selfancestor,'velocity':velocity,'epsilon':epsilon,'heads':heads,'ot_error':error,'self_ot_error':selferror,'global_mean_preservation_error':mean_error,'seed':seed}


def fit_boundary_family(Zearly,Zlate,early_ids,late_ids,early_labels,late_labels,parent,children,seed,early_global,late_global):
 from sklearn.neighbors import NearestNeighbors
 late_nn=NearestNeighbors(n_neighbors=min(30,len(late_global)),algorithm='brute').fit(Zlate[late_global]);early_nn=NearestNeighbors(n_neighbors=min(30,len(early_global)),algorithm='brute').fit(Zearly[early_global])
 near_late=late_global[late_nn.kneighbors(Zearly[early_ids],return_distance=False)];near_early=early_global[early_nn.kneighbors(Zlate[late_ids],return_distance=False)]
 early_prior=np.zeros(len(Zearly));late_prior=np.zeros(len(Zlate));early_prior[early_ids]=np.mean(np.isin(late_labels[near_late],children),axis=1);late_prior[late_ids]=np.mean(early_labels[near_early]==parent,axis=1)
 fit=fit_weighted_family(Zearly,Zlate,early_ids,late_ids,late_labels,children,seed,early_prior,late_prior)
 fit['boundary_support']={'early_ids':early_ids,'late_ids':late_ids,'early_weights':early_prior[early_ids],'late_weights':late_prior[late_ids],'early_global_ids':early_global,'late_global_ids':late_global,'early_mean_compatibility':float(early_prior[early_ids].mean()),'late_mean_compatibility':float(late_prior[late_ids].mean()),'early_zero_support_count':int(np.sum(early_prior[early_ids]==0)),'late_zero_support_count':int(np.sum(late_prior[late_ids]==0))}
 return fit
