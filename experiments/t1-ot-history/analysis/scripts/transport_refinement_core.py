"""Pure, fixed alternatives for training support and source quadrature diagnostics."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist
from sklearn.neighbors import NearestNeighbors
from joint_family_core import weighted_transport


def bridge_head(head):
    """Learn the same corrected velocities at four positions along each path.

    The four observations have total weight one per original anchor; hence
    ridge 0.4 instead of 0.1 in the unnormalized kernel system. No new labels.
    """
    velocity = head.get('corrected_velocity', head.get('velocity'))
    anchors = np.concatenate([head['anchors'] - (1-t)*velocity
                              for t in np.linspace(0, 1, 4)])
    responses = np.tile(velocity, (4, 1))
    bw = head['kernel_bandwidth_squared']
    gram = np.exp(-cdist(anchors, anchors, 'sqeuclidean')/(2*bw)) + .4*np.eye(len(anchors))
    mean = responses.mean(0)
    return {**head, 'anchors': anchors, 'gram': gram,
            'corrected_mean': mean,
            'corrected_coef': cho_solve(cho_factor(gram), responses-mean),
            'bridge_times': np.linspace(0, 1, 4), 'ridge': .4}


def weighted_branch(Zearly, Zlate, early_ids, late_ids, late_anchors):
    """Retain exact 30-NN frequency mass instead of flattening a PPS sample.

    All positive-weight early neighbors are included; no source resampling.
    Target anchors are identical to the independent baseline for the ablation.
    This is an expression-conditioned source distribution, not a lineage map.
    """
    nn = NearestNeighbors(n_neighbors=min(30, len(early_ids)), algorithm='brute').fit(Zearly[early_ids])
    near = early_ids[nn.kneighbors(Zlate[late_ids], return_distance=False)]
    counts = np.bincount(near.ravel(), minlength=len(Zearly)).astype(float)
    active = np.flatnonzero(counts)
    a = counts[active]/counts.sum()
    E, L = Zearly[active], Zlate[late_anchors]
    b = np.full(len(L), 1/len(L))
    cost = cdist(E, L, 'sqeuclidean')
    epsilon = .1*np.median(cost[cost > 0])
    _, ancestor, err = weighted_transport(E, L, a, b, epsilon)
    _, self_ancestor, selferr = weighted_transport(L, L, b, b, epsilon)
    vel = self_ancestor-ancestor
    raw = L-ancestor
    bw = max(float(np.median(pdist(L, 'sqeuclidean'))), 1e-8)
    gram = np.exp(-cdist(L, L, 'sqeuclidean')/(2*bw))+.1*np.eye(len(L))
    mean = vel.mean(0)
    return {'anchors': L, 'gram': gram, 'kernel_bandwidth_squared': bw,
            'cap': float(np.quantile(np.linalg.norm(raw, axis=1), .95)),
            'corrected_velocity': vel, 'corrected_mean': mean,
            'corrected_coef': cho_solve(cho_factor(gram), vel-mean),
            'ancestor': ancestor, 'self_ancestor': self_ancestor,
            'epsilon': epsilon, 'ot_error': err, 'self_ot_error': selferr,
            'early_indices': active, 'early_marginals': a,
            'late_indices': late_anchors}


def moving_forecast(source, head, start=1., horizon=.25, steps=4):
    """Velocity regression on anchors advected along their fixed OT paths.

    Observed path endpoints are late-velocity and late (debiased displacement).
    Four Euler steps and the original ridge, bandwidth, speed cap are retained.
    The continuation beyond t=1 is an explicit constant-path-velocity assumption.
    """
    velocity = head.get('corrected_velocity', head.get('velocity'))
    mean = velocity.mean(0)
    bw = head['kernel_bandwidth_squared']
    pos = source.copy()
    supports = []
    for step in range(steps):
        t = start+step*horizon/steps
        anchors = head['anchors']+(t-1)*velocity
        gram = np.exp(-cdist(anchors, anchors, 'sqeuclidean')/(2*bw))+.1*np.eye(len(anchors))
        chol = cho_factor(gram)
        coef = cho_solve(chol, velocity-mean)
        k = np.exp(-cdist(pos, anchors, 'sqeuclidean')/(2*bw))
        support = np.clip(np.sum(k*cho_solve(chol,k.T).T,axis=1),0,1)
        vel = mean+k@coef
        vel *= np.minimum(1,head['cap']/np.maximum(np.linalg.norm(vel,axis=1),1e-12))[:,None]
        pos += horizon/steps*support[:,None]*vel
        supports.append(support)
    return pos, np.mean(supports,axis=0)


def head_from_velocity(anchors, velocity, cap):
    """Fixed ridge.1, median squared-distance bandwidth, empirical mean intercept."""
    bw=max(float(np.median(pdist(anchors,'sqeuclidean'))),1e-8)
    gram=np.exp(-cdist(anchors,anchors,'sqeuclidean')/(2*bw))+.1*np.eye(len(anchors))
    mean=velocity.mean(0)
    return {'anchors':anchors,'corrected_velocity':velocity,'corrected_mean':mean,
            'corrected_coef':cho_solve(cho_factor(gram),velocity-mean),'gram':gram,
            'kernel_bandwidth_squared':bw,'cap':cap}
