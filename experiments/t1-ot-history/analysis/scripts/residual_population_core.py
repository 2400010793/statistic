"""One additional calibrated direction within the existing protected state."""
import numpy as np
from scipy.linalg import null_space

def fit_residual_direction(source,base,guard,history,early_projection,late_projection,horizon=1.,use_history=True):
    source=np.asarray(source,dtype=float);base=np.asarray(base,dtype=float)
    movement=(base-source)@guard.T
    expected=horizon*(guard@history) if use_history else np.zeros(len(guard))
    residual=expected-movement.mean(0)
    # Noise-energy shrinkage in orthonormal protected coordinates; no target labels.
    se=horizon**2*(np.var(early_projection,axis=0,ddof=1)/len(early_projection)+np.var(late_projection,axis=0,ddof=1)/len(late_projection))
    se+=np.var(movement,axis=0,ddof=1)/len(movement)
    norm=float(np.linalg.norm(residual));noise=float(se.sum());weight=float(np.clip(1-noise/max(norm*norm,1e-15),0,1))
    if norm<1e-10 or weight==0:return {'axis':np.zeros(guard.shape[1]),'guard':guard.copy(),'length':0.,'weight':weight,'raw_length':norm,'noise_energy':noise,'expected':expected,'predicted':movement.mean(0),'horizon':horizon}
    unit=residual/norm;axis=unit@guard;transverse=null_space(unit[None,:]).T@guard
    return {'axis':axis,'guard':transverse,'length':norm*weight,'weight':weight,'raw_length':norm,'noise_energy':noise,'expected':expected,'predicted':movement.mean(0),'horizon':horizon}
