"""Protect old neural coordinates plus latest-stage population variation."""
import numpy as np
from sklearn.decomposition import PCA
from shared_gene_axis_core import fit_shared_axis

MIN_REFERENCE=64

def fit_protection(Xlate,V,seed=2026111706):
    rng=np.random.default_rng(seed);ix=np.sort(rng.choice(Xlate.shape[0],min(2000,Xlate.shape[0]),replace=False))
    values=Xlate[ix].toarray().astype(np.float32)
    pca=PCA(n_components=30,svd_solver='randomized',random_state=seed,iterated_power=4).fit(values)
    # QR produces an orthonormal basis spanning both representations.
    Q=np.linalg.qr(np.vstack([V,pca.components_]).T,mode='reduced')[0].T
    assert np.max(abs(Q@Q.T-np.eye(len(Q))))<1e-8
    assert np.linalg.norm(V-(V@Q.T)@Q)<1e-8
    return {'basis':Q,'latest_components':pca.components_.astype(float),'sample_indices':ix,'seed':seed,'explained_variance_ratio':pca.explained_variance_ratio_}

def fit_expanded_axis(E,L,Q,seed=0):
    fit=fit_shared_axis(E,L,Q,seed=seed)
    enabled=min(E.shape[0],L.shape[0])>=MIN_REFERENCE
    fit['enabled']=enabled;fit['n_early']=E.shape[0];fit['n_late']=L.shape[0]
    fit['unmasked_length']=fit['length']
    if not enabled:fit['axis']=np.zeros_like(fit['axis']);fit['residual']=np.zeros_like(fit['residual']);fit['length']=0.
    fit['fallback_rule']='No additional correction when either training stage has fewer than64 cells; keep official-best prediction.'
    return fit
