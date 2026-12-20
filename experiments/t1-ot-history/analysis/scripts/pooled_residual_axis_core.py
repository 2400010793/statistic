"""Population mean estimation using all compatible neighbors, not OT anchor draws."""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from residual_axis_core import mean_and_variance

def fit_pooled_axis(X0,X1,Z0,Z1,early_ids,late_ids,V,early_labels=None,expected=None):
 nn=NearestNeighbors(n_neighbors=min(30,len(early_ids)),algorithm='brute').fit(Z0[early_ids]);near=early_ids[nn.kneighbors(Z1[late_ids],return_distance=False)];counts=np.bincount(near.ravel(),minlength=X0.shape[0]).astype(float)
 if expected is not None:counts[early_labels!=expected]=0
 pool=np.flatnonzero(counts);assert len(pool)>1;w=counts[pool]/counts[pool].sum();a=X0[pool].astype(float);ma=np.asarray(a.T@w).ravel();second=np.asarray(a.multiply(a).T@w).ravel();w2=float(w@w);va=np.maximum(second-ma*ma,0)/max(1-w2,1e-12);mb,vb=mean_and_variance(X1[late_ids]);d=mb-ma;se2=va*w2+vb/len(late_ids)
 tau2=max(float(np.mean(d*d-se2)),0.);shrink=np.divide(tau2,tau2+se2,out=np.zeros_like(se2),where=(tau2+se2)>0);stable=shrink*d;residual=stable-V.T@np.linalg.solve(V@V.T,V@stable);length=float(np.linalg.norm(residual));axis=residual/length if length>1e-10 else np.zeros_like(residual)
 return {'history':d,'sampling_variance':se2,'prior_variance':tau2,'shrinkage':shrink,'shrunken_history':stable,'residual':residual,'axis':axis,'length':length,'early_indices':pool,'early_weights':w,'late_indices':late_ids,'effective_early_n':1/w2,'n_late':len(late_ids),'uncertainty_note':'Plug-in weighted-cell variance, conditional on data-derived matching weights; ignores matching selection and embryo dependence.'}
