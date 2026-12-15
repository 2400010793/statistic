"""Shared paths, early-only utilities and controls for the crossed experiment."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLOCK = HERE.parent / 't1_clock_transfer_20261215'
EARLY = HERE.parent / 't1_readiness_20261215'
sys.path[:0] = [str(CLOCK), str(EARLY)]
from research import (load_stage, score, select, bracket, save, read, digest, project,
                      K, P, SEED, NTRAIN, POOLS, mean_x)
from core import group_means, transform, csr_digest

KEYS = ['main', 'split_1', 'split_2', 'split_3', 'split_4']
SOURCES = ('copy', 'clock', 'trend', 'limited', 'near', 'far')
CORE = ('copy', 'trend')


def daysplit(n, day, j):
    return np.random.default_rng(26121500 + day + j*100).permutation(n)


def hash_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        x = np.ascontiguousarray(a)
        h.update(str((x.shape, x.dtype.str)).encode())
        h.update(x.view('u1'))
    return h.hexdigest()


def forms(key):
    return ('raw','step','reverse','pooled') if key == 'main' else ('raw','step')


def edit(x, groups, a, b, pooled, mode):
    if mode == 'raw':
        return x, np.zeros(len(groups))
    assert mode in ('step','pooled','reverse')
    prev = b-pooled if mode == 'pooled' else a
    return transform(x, groups, prev, b, -.25 if mode == 'reverse' else .25)


def square_dist(z):
    g = z @ z.T
    d = np.diag(g).copy()
    return np.maximum(d[:,None] + d - 2*g, 0.)


def guard_pairs(z, center, g, pairs, scores, limited):
    """Fix every ordered group-pair swap count. No target summaries enter."""
    v = z - center
    en = np.einsum('ij,ij->i', v, v)
    near = pairs[:,:,0].copy()
    far = near.copy()
    checks = []
    for i, (left, right) in enumerate(pairs.transpose(0,2,1)):
        dot = np.einsum('ij,ij->i', v[left], v[right])
        delta = np.sqrt(np.maximum(en[left]**2 + en[right]**2 - 2*dot**2, 0.))
        ids = g[left]*K + g[right]
        swap = (limited[i] == right)
        assert np.all(scores[right[swap]] > scores[left[swap]])
        counts = np.bincount(ids[swap], minlength=K*K)
        for key in np.flatnonzero(counts):
            pos = np.flatnonzero(ids == key)
            m = counts[key]
            for sign, arm in [(1,near), (-1,far)]:
                chosen = pos[np.argsort(sign*delta[pos], kind='stable')[:m]]
                arm[i,chosen] = right[chosen]
        row = {}
        for name,arm in [('limited',limited), ('near',near), ('far',far)]:
            where = arm[i] == right
            assert np.array_equal(np.bincount(ids[where],minlength=K*K),counts)
            assert np.array_equal(np.bincount(g[arm[i]],minlength=K),np.bincount(g[limited[i]],minlength=K))
            row[name] = dict(swaps=int(where.sum()),mean_cost=delta[where].mean(),
                             reselected=int(np.sum(arm[i]!=limited[i])))
        assert row['near']['mean_cost'] <= row['limited']['mean_cost'] <= row['far']['mean_cost']
        checks.append(row)
    return near,far,checks
