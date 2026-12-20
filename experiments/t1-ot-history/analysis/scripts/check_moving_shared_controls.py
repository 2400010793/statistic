"""Matched-label null and synthetic known-shift controls for the shared moving field."""
from pathlib import Path
import hashlib,json
import numpy as np
import scipy.sparse as sp
import anndata as ad
import joblib
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from crosslabel_core import fit_expert,cosine
from transport_refinement_core import moving_forecast,head_from_velocity
from residual_axis_core import decode

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/results/moving_shared_round29';SEED=20261210
solver_retries=[]
def checked_fit(early,late):
    # Preserve the existing solver and every successful result; only increase
    # iteration budget on an actual numerical nonconvergence, never tolerance.
    try:return fit_expert(early,late)
    except AssertionError as error:
        old_error=str(error)
    cost=cdist(early,late,'sqeuclidean');epsilon=.1*np.median(cost[cost>0])
    def solve(E,L):
        K=-cdist(E,L,'sqeuclidean')/epsilon;u=np.zeros(len(E));v=np.zeros(len(L));err=np.inf
        for iteration in range(40000):
            u=-np.log(len(E))-logsumexp(K+v[None,:],axis=1);v=-np.log(len(L))-logsumexp(K+u[:,None],axis=0)
            if iteration%25==0:
                P=np.exp(K+u[:,None]+v[None,:]);err=max(np.max(abs(P.sum(1)-1/len(E))),np.max(abs(P.sum(0)-1/len(L))))
                if err<1e-8:break
        P=np.exp(K+u[:,None]+v[None,:]);assert err<1e-6,err
        return P.T@E/P.sum(0)[:,None],float(err),iteration+1
    ancestor,err,it=solve(early,late);self_ancestor,se,si=solve(late,late);raw=late-ancestor;vel=self_ancestor-ancestor;cap=float(np.quantile(np.linalg.norm(raw,axis=1),.95))
    head=head_from_velocity(late,vel,cap)
    solver_retries.append({'initial_error':old_error,'cross_error':err,'self_error':se,'cross_iterations':it,'self_iterations':si,'n_early':len(early),'n_late':len(late)})
    print(json.dumps({'solver_retry':solver_retries[-1]}),flush=True)
    return {**head,'raw_velocity':raw,'corrected_velocity':vel,'ancestor':ancestor,'self_ancestor':self_ancestor,'epsilon':epsilon}
PLAN={'seed':SEED,'scope':'Mechanism controls in E9.5, not future validation. PCA is shared with candidate, not an independently fitted representation.',
      'null':'For each of11 shared labels, split E9.5 into40%early-reference,40%late-reference,20%probe. Three deterministic partitions; at most384 anchors and16 probes. Fit raw and self-debiased OT moving heads. Source-support constrained decode to compare false gene movement. Same-cloud identity checked separately.',
      'signal':'Add a fixed random direction of norm2 in PCA20 to late references and probes; refit cross/self OT. Compare debiased forecast increment against .5*known shift, subtracting the unshifted forecast. No gene truth or nonlinear future behavior implied.',
      'fixed':'moving field horizon.5,8steps; bandwidth/ridge/cap same rules as candidate. One prespecified perturbation size, no sweep.',
      'gates_before_run':{'same_cloud_zero_atol':1e-10,'null_macro_relative_max':.8,'null_improving_types_min':9,'signal_mean_cosine_min':.9,'signal_min_type_cosine':.8,'signal_type_response_range':[.5,1.5]}}
(OUT/'controls_plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
fitted=joblib.load(ROOT/'analysis/results/architecture_round4/fitted_neural_flow.joblib');V=fitted['pca_components'];types=fitted['types'];a=ad.read_h5ad(ROOT/'data/raw/T1/E9.5_RNA.h5ad');X=sp.csr_matrix(a.X);labels=a.obs['celltype'].astype(str).to_numpy();Z=np.asarray(X@V.T);rows=[];fits={};identitymax=0
for rep in range(3):
    rng=np.random.default_rng(SEED+rep)
    for c in types:
        ids=rng.permutation(np.flatnonzero(labels==c));n=int(.4*len(ids));early=np.sort(rng.choice(ids[:n],min(384,n),replace=False));late=np.sort(rng.choice(ids[n:2*n],min(384,n),replace=False));probe=ids[2*n:][:16]
        f=checked_fit(Z[early],Z[late]);raw=head_from_velocity(f['anchors'],f['raw_velocity'],f['cap']);correct=head_from_velocity(f['anchors'],f['corrected_velocity'],f['cap']);source=X[probe].toarray();motions={};goals={}
        for m,e in [('raw',raw),('debiased',correct)]:
            goal,_=moving_forecast(Z[probe],e,horizon=.5,steps=8);goals[m]=goal;pred=source.copy()
            for j in range(len(source)):pred[j],conv,accepted,niter=decode(source[j],goal[j],V)
            motions[m]=float(np.linalg.norm(pred.astype(float)-source,axis=1).mean())
        identity=checked_fit(Z[late],Z[late]);identitymax=max(identitymax,float(np.max(abs(identity['corrected_velocity']))))
        shift=rng.normal(size=V.shape[0]);shift*=2/np.linalg.norm(shift);shiftfit=checked_fit(Z[early],Z[late]+shift);shifthead=head_from_velocity(shiftfit['anchors'],shiftfit['corrected_velocity'],shiftfit['cap']);shiftfuture,_=moving_forecast(Z[probe]+shift,shifthead,horizon=.5,steps=8)
        increment=(shiftfuture-shift-goals['debiased']).mean(0);expected=.5*shift
        row={'repeat':rep,'celltype':c,'n_probe':len(probe),'raw_false_gene_motion':motions['raw'],'debiased_false_gene_motion':motions['debiased'],'response_cosine':float(cosine(increment,expected)),'response_norm_ratio':float(np.linalg.norm(increment)/np.linalg.norm(expected))};rows.append(row)
        fits[f'{rep}_{c}']={'early_indices':early,'late_indices':late,'probe_indices':probe,'null_fit':f,'known_shift':shift,'shifted_fit':shiftfit}
    print(json.dumps({'repeat':rep,'completed_types':len(types)}),flush=True)
keys=['raw_false_gene_motion','debiased_false_gene_motion','response_cosine','response_norm_ratio'];by=[{'celltype':c,**{k:float(np.mean([r[k] for r in rows if r['celltype']==c])) for k in keys}} for c in types];nullratio=float(np.mean([r['debiased_false_gene_motion'] for r in by])/np.mean([r['raw_false_gene_motion'] for r in by]));wins=sum(r['debiased_false_gene_motion']<r['raw_false_gene_motion'] for r in by)
g={'same_cloud_identity':identitymax<=1e-10,'null_macro':nullratio<=.8,'null_types':wins>=9,'signal_mean':np.mean([r['response_cosine'] for r in by])>=.9,'signal_types':all(r['response_cosine']>=.8 for r in by),'signal_magnitudes':all(.5<=r['response_norm_ratio']<=1.5 for r in by)}
report={**PLAN,'rows':rows,'by_type':by,'same_cloud_max_velocity':identitymax,'null_relative':nullratio,'null_type_wins':wins,'gates':{k:bool(v) for k,v in g.items()},'gate_passed':bool(all(g.values())),'solver_retries':solver_retries,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
joblib.dump(fits,OUT/'control_fits.joblib',compress=3);(OUT/'controls_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'gates':report['gates'],'null_relative':nullratio,'by_type':by}),flush=True)
