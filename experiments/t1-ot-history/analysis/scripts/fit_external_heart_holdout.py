"""Refit the T1 baselines and R40 architecture on the two early WT stages."""
import copy
import json
import numpy as np
from scipy import sparse
from scipy.linalg import null_space
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits
from external_heart_stages import DATA, OUT, digest, load_stage
from expanded_protection_core import fit_expanded_axis, fit_protection
from protected_residual_decoder import protected_decode
from residual_axis_core import decode, estimate_axis
from soft_pair_flow_core import coupling, predict_flow

SEED = 20261118
HORIZON = 0.5 * (9.25-8.25) / (8.25-7.75)


def fit_velocity(zs, labels, rng):
    both = np.vstack(zs)
    center = both.mean(0)
    scale = np.maximum(both.std(0), 0.1)
    types = sorted(set(labels[0]) & set(labels[1]))
    inputs, targets, masks, caps = [], [], [], {}
    for i, group in enumerate(types):
        stages = []
        for z, lab in zip(zs, labels):
            ix = np.flatnonzero(lab == group)
            stages.append(z[rng.choice(ix, min(384,len(ix)),replace=False)])
        early, late = stages
        ancestor = coupling(early,late)['ancestor']
        velocity = late - ancestor
        caps[group] = np.quantile(np.linalg.norm(velocity,axis=1),0.95)
        valid = np.zeros(len(late),bool)
        valid[rng.choice(len(late),max(1,len(late)//5),replace=False)] = True
        times = np.column_stack([np.zeros(len(late)),rng.random((len(late),2)),np.ones(len(late))])
        points = ancestor[:,None,:] + times[:,:,None]*velocity[:,None,:]
        onehot = np.zeros((4*len(late),len(types)))
        onehot[:,i] = 1
        inputs.append(np.column_stack([(points.reshape(-1,20)-center)/scale,onehot]))
        targets.append(np.repeat(velocity/scale,4,axis=0))
        masks.append(np.repeat(~valid,4))
    features = np.vstack(inputs).astype('float32')
    y = np.vstack(targets).astype('float32')
    train = np.concatenate(masks)
    net = MLPRegressor(hidden_layer_sizes=(64,64),activation='tanh',alpha=.001,
                       batch_size=256,learning_rate_init=.001,random_state=SEED)
    best_loss, best_epoch = np.inf, 0
    for epoch in range(1,121):
        net.partial_fit(features[train],y[train])
        loss = np.mean((net.predict(features[~train])-y[~train])**2)
        if loss < best_loss - 1e-6:
            best_loss, best_epoch, best = loss, epoch, copy.deepcopy(net)
        if epoch-best_epoch >= 20:
            break
    return dict(network=best,types=types,center=center,scale=scale,caps=caps),best_epoch


def train():
    rng = np.random.default_rng(SEED)
    stage_names = ['E7.75','E8.25']
    panel = np.logical_or.reduce([np.asarray(sparse.load_npz(DATA/f'{s}.npz').sum(0)).ravel()>0 for s in stage_names])
    early, late = [load_stage(s,panel) for s in stage_names]
    samples = [rng.choice(x.shape[0],min(1500,x.shape[0]),replace=False) for x in (early,late)]
    sample = sparse.vstack([x[ix] for x,ix in zip((early,late),samples)]).toarray()
    basis = PCA(20,svd_solver='randomized',random_state=SEED).fit(sample).components_.astype(float)
    del sample
    zs = [np.asarray(x@basis.T) for x in (early,late)]
    clusters = KMeans(12,n_init=10,random_state=SEED).fit(np.vstack([z[ix] for z,ix in zip(zs,samples)]))
    labels = [clusters.predict(z) for z in zs]
    model, epoch = fit_velocity(zs,labels,rng)
    print('flow fitted',epoch,flush=True)
    source = rng.choice(late.shape[0],512,replace=False)
    base = late[source].toarray()
    ridge, neural = base.copy(), base.copy()
    guard = fit_protection(late,basis,SEED)['basis']
    within = base.copy()
    diagnostics = []
    for k in model['types']:
        a = np.flatnonzero(labels[0]==k)
        b = np.flatnonzero(labels[1]==k)
        ix = np.flatnonzero(labels[1][source]==k)
        if not len(ix):
            continue
        delta = np.asarray(late[b].mean(0,dtype=float)-early[a].mean(0,dtype=float)).ravel()
        ridge[ix] = np.maximum(base[ix]+HORIZON*delta,0)
        future = predict_flow(model,zs[1][source[ix]],k,HORIZON)
        dist = cdist(future,zs[1][b],'sqeuclidean')
        nearest = np.argsort(dist,axis=1)[:,:5]
        residual = fit_expanded_axis(early[a],late[b],guard,seed=SEED+int(k)) if min(len(a),len(b))>=64 else None
        for j, row in enumerate(ix):
            d = dist[j,nearest[j]]
            w = np.exp(-(d-d.min())/max(np.median(d),1e-8))
            donor = b[rng.choice(nearest[j],p=w/w.sum())]
            old = late[donor].toarray().ravel()
            diff = (future[j]-zs[1][donor])@basis
            gain = np.exp(np.clip(.5*diff/(old+.25),-np.log(2),np.log(2)))
            counts = np.expm1(old*gain)
            anchor = np.log1p(10000*counts/counts.sum()).astype(np.float32)
            neural[row] = decode(anchor,future[j],basis)[0]
            within[row] = neural[row]
            if residual is not None:
                axis = residual['axis']
                goal = base[row]@axis+HORIZON*residual['length']
                within[row] = protected_decode(neural[row],guard,axis,goal)[0]
        diagnostics.append([int(k),len(a),len(b),len(ix)])
        print('cluster decoded',diagnostics[-1],flush=True)
    hist = estimate_axis(early,late,np.empty((0,early.shape[1])))['shrunken_history']
    coeff = guard@hist
    length = np.linalg.norm(coeff)
    axis = (coeff/length)@guard
    guarded = null_space((coeff/length)[None,:]).T@guard
    assert len(guarded)==49
    shift = .5*((base.mean(0,dtype=float)-within.mean(0,dtype=float))@axis+HORIZON*length)
    final = np.stack([protected_decode(x,guarded,axis,x@axis+shift)[0] for x in within])
    assert np.array_equal(neural>0,final>0)
    assert np.max(np.abs((final.astype(float)-within)@guarded.T))<1e-5
    assert np.allclose(np.expm1(final.astype(float)).sum(1),10000,rtol=1e-6)
    values = dict(copy_last=base,ridge_shift=ridge,neural_decode=neural,r40_refit=final)
    for name, value in values.items():
        assert np.isfinite(value).all() and value.min()>=0
        np.save(OUT/f'{name}.npy',value)
    np.savez(OUT/'fit_indices.npz',source=source,panel=panel,
             pca_basis=basis, cluster_centers=clusters.cluster_centers_)
    files=[OUT/f'{name}.npy' for name in values]+[OUT/'fit_indices.npz']
    (OUT/'frozen_fit.json').write_text(json.dumps(dict(seed=SEED,horizon=HORIZON,
        stages=stage_names,n_genes=int(panel.sum()),neural_epoch=epoch,clusters=diagnostics,
        sha256={p.name:digest(p) for p in files}),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        train()
