"""Replicated full-gene mean direction outside PCA, for shared cell types."""
import numpy as np
from residual_axis_core import estimate_axis,mean_and_variance
from consensus_residual_axis_core import residual_projection,consensus_residual

def fit_shared_axis(early,late,V,seed=0):
    full=estimate_axis(early,late,V);rng=np.random.default_rng(seed);pairs=[];partitions=[]
    for rep in range(4):
        E=np.array_split(rng.permutation(early.shape[0]),2);L=np.array_split(rng.permutation(late.shape[0]),2);rr=[]
        for side in range(2):
            ma,_=mean_and_variance(early[E[side]]);mb,_=mean_and_variance(late[L[side]])
            rr.append(residual_projection(mb-ma,V))
        pairs.append(rr);partitions.append({'early':E,'late':L})
    residual,rel,signal,noise=consensus_residual(full['residual'],np.asarray(pairs),V)
    length=float(np.linalg.norm(residual));assert length<=full['length']+1e-8
    return {**full,'eb_residual':full['residual'],'residual':residual,'length':length,'axis':residual/length if length>1e-10 else np.zeros_like(residual),
            'reliability':rel,'signal_squared':signal,'noise_variance':noise,'inner_partitions':partitions,'seed':seed,
            'interpretation':'Empirical-Bayes variance shrinkage followed by four complementary-half reliability contractions. Cell splits are not biological replicates or calibrated probabilities.'}
