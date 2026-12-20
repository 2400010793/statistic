"""Frozen descriptive metrics reused from round26; not official skill scores."""
import numpy as np
from scipy.spatial.distance import cdist, pdist


def variogram(x, pairs):
    return np.concatenate([np.sqrt(np.abs(x[:, p[:, 0]]-x[:, p[:, 1]])).mean(0, dtype=float)
                           for p in np.array_split(pairs, 20)])


def mmd(x, y):
    xx, yy, xy = cdist(x, x, 'sqeuclidean'), cdist(y, y, 'sqeuclidean'), cdist(x, y, 'sqeuclidean')
    bw = max(float(np.median(pdist(y, 'sqeuclidean'))), 1e-8)
    values = []
    for scale in [.25, .5, 1, 2, 4]:
        a, b, c = np.exp(-xx/(2*bw*scale)), np.exp(-yy/(2*bw*scale)), np.exp(-xy/(2*bw*scale))
        values.append((a.sum()-len(x))/(len(x)*(len(x)-1))+(b.sum()-len(y))/(len(y)*(len(y)-1))-2*c.mean())
    return float(np.mean(values))
