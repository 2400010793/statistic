"""Small ridge head for state-dependent residual-axis speed; no target access."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


def fit_state_head(E, L, V, axis_fit):
    if not axis_fit['enabled'] or axis_fit['length'] < 1e-10:
        return {'enabled': False}
    ze, zl = np.asarray(E @ V.T), np.asarray(L @ V.T)
    cost = cdist(ze, zl, 'sqeuclidean')
    eps = .1 * np.median(cost[cost > 0])
    logk = -cost / eps
    u, v = np.zeros(len(ze)), np.zeros(len(zl))
    for it in range(2000):
        u = -np.log(len(ze)) - logsumexp(logk + v[None, :], axis=1)
        v = -np.log(len(zl)) - logsumexp(logk + u[:, None], axis=0)
        if it % 25 == 0:
            p = np.exp(logk + u[:, None] + v[None, :])
            err = max(abs(p.sum(1) - 1 / len(ze)).max(), abs(p.sum(0) - 1 / len(zl)).max())
            if err < 1e-6:
                break
    assert err < 1e-5
    weights = p / p.sum(0)[None, :]
    ancestor = weights.T @ ze
    raw = np.asarray(L @ axis_fit['axis']).ravel() - weights.T @ np.asarray(E @ axis_fit['axis']).ravel()
    spread = max(float(raw.std()), 1e-8)
    modulation = .5 * np.tanh((raw - raw.mean()) / spread)
    modulation -= modulation.mean()
    modulation *= min(1., .5 / max(abs(modulation).max(), 1e-12))
    points = np.concatenate([ancestor + t * (zl - ancestor) for t in [0., 1/3, 2/3, 1.]])
    y = np.tile(modulation, 4)
    center, scale = points.mean(0), np.maximum(points.std(0), .1)
    f = (points - center) / scale
    # Fixed mean-square objective + ||beta||^2; no hyperparameter search.
    beta = np.linalg.solve(f.T @ f + len(f) * np.eye(f.shape[1]), f.T @ y)
    return {'enabled': True, 'center': center, 'scale': scale, 'beta': beta,
            'radius95': float(np.quantile(np.linalg.norm(f, axis=1), .95)),
            'training_modulation_std': float(modulation.std()),
            'derived_label_training_mse': float(np.mean((f @ beta - y)**2)),
            'constant_derived_label_mse': float(np.mean(y**2)),
            'ot_marginal_error': float(err), 'n_early': len(ze), 'n_late': len(zl)}


def speed(head, z):
    if not head['enabled']:
        return np.ones(len(z))
    f = (z - head['center']) / head['scale']
    trust = np.minimum(1., head['radius95'] / np.maximum(np.linalg.norm(f, axis=1), 1e-12))
    return 1. + np.clip((f @ head['beta']) * trust, -.5, .5)


def flow(model, z, celltype, head, horizon):
    """Original neural integration with a separate scalar speed integral."""
    pos = z.copy(); integral = np.zeros(len(z)); steps = int(round(horizon * 16))
    onehot = np.zeros((len(z), len(model['types'])))
    onehot[:, model['types'].index(celltype)] = 1
    for _ in range(steps):
        integral += (horizon / steps) * speed(head, pos)
        features = np.concatenate([(pos - model['center']) / model['scale'], onehot], axis=1).astype(np.float32)
        velocity = model['network'].predict(features) * model['scale']
        velocity *= np.minimum(1., model['caps'][celltype] / np.maximum(np.linalg.norm(velocity, axis=1), 1e-12))[:, None]
        pos += (horizon / steps) * velocity
    return pos, integral
