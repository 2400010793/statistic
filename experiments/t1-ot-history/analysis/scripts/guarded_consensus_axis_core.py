"""Apply nested reliability on top of, not instead of, the existing noise shrinkage."""
import numpy as np
from consensus_residual_axis_core import fit_consensus_axis,consensus_residual

def guard_consensus(fit,V):
 residual,rel,signal,noise=consensus_residual(fit['pooled_residual'],fit['inner_paired_residuals'],V)
 length=float(np.linalg.norm(residual));assert length<=np.linalg.norm(fit['pooled_residual'])+1e-8
 return {**fit,'unprotected_consensus_residual':fit['residual'],'residual':residual,'axis':residual/length if length>1e-10 else np.zeros_like(residual),'length':length,'reliability':rel,'replicated_signal_squared':signal,'full_mean_noise_variance':noise,'noise_guard':'Keep round20 empirical-Bayes residual shrinkage, then apply positive-semidefinite reliability/nullspace contraction. Residual norm cannot exceed the original pooled residual.'}

def fit_guarded_consensus_axis(*args,**kwargs):
 fit=fit_consensus_axis(*args,**kwargs);return guard_consensus(fit,args[6])
