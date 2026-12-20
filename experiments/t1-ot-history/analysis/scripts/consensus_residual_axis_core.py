"""Training-only complementary-half reliability for residual gene directions."""
import numpy as np
from pooled_residual_axis_core import fit_pooled_axis

def residual_projection(d,V):return d-V.T@np.linalg.solve(V@V.T,V@d)

def consensus_residual(full_residual,paired_residuals,V):
 a=paired_residuals[:,0];b=paired_residuals[:,1]
 # Complementary halves have twice the full-sample variance under IID sampling.
 signal=np.maximum(np.mean(a*b,axis=0),0);noise=np.mean((a-b)**2,axis=0)/4
 reliability=np.divide(signal,signal+noise,out=np.zeros_like(signal),where=(signal+noise)>1e-20)
 proposal=reliability*full_residual;weightedV=V*reliability;gram=weightedV@V.T
 if reliability.max()<=1e-12:return np.zeros_like(proposal),reliability,signal,noise
 # Reliability-weighted nullspace projection leaves rejected genes exactly zero.
 coef=np.linalg.pinv(gram,rcond=1e-10)@(V@proposal);r=proposal-weightedV.T@coef
 assert np.max(abs(V@r))<1e-7
 return r,reliability,signal,noise

def fit_consensus_axis(X0,X1,Z0,Z1,early_ids,late_ids,V,early_labels=None,expected=None,seed=20261130):
 full=fit_pooled_axis(X0,X1,Z0,Z1,early_ids,late_ids,V,early_labels,expected);rng=np.random.default_rng(seed);pairs=[];partitions=[]
 for repetition in range(4):
  eh=np.array_split(rng.permutation(early_ids),2);lh=np.array_split(rng.permutation(late_ids),2);rr=[]
  for side in range(2):
   f=fit_pooled_axis(X0,X1,Z0,Z1,eh[side],lh[side],V,early_labels,expected);rr.append(residual_projection(f['history'],V))
  pairs.append(rr);partitions.append({'early_halves':eh,'late_halves':lh})
 pair=np.asarray(pairs);raw=residual_projection(full['history'],V);residual,rel,signal,noise=consensus_residual(raw,pair,V);length=float(np.linalg.norm(residual));axis=residual/length if length>1e-10 else np.zeros_like(residual)
 return {**full,'pooled_residual':full['residual'],'residual':residual,'axis':axis,'length':length,'raw_residual':raw,'reliability':rel,'replicated_signal_squared':signal,'full_mean_noise_variance':noise,'inner_paired_residuals':pair,'inner_partitions':partitions,'inner_seed':seed,'inner_repetitions':4,'uncertainty_note':'Training-only repeated complementary splits recompute neighbor weights. Repetitions overlap, weights are data-dependent, PCA is fixed, cells are not biological replicates. Reliability is a heuristic, not a calibrated probability.'}
