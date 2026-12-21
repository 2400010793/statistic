"""Post-hoc equal-chamber analysis of already-frozen estimates, holding sample size fixed."""
from score_ext import *
from fit_ext import I
import gzip
def zones(age,metadata):
 sel=[r for r in csv.DictReader(gzip.open(metadata,'rt')) if r['stage']==age]
 identity=hashlib.sha256(('\n'.join(r['']for r in sel)).encode()).hexdigest()
 assert identity==json.loads((I/'record.json').read_text())['verified_stages'][age]['ids_sha256']
 return np.array([r['zone']for r in sel])
def indices(zone,seed,n,balance):
 order=np.random.default_rng(seed).permutation(len(zone))
 if not balance:return np.split(order[:n*300],n)
 groups=[order[zone[order]==u][:n*75]for u in ['LA','RA','LV','RV']]
 assert all(len(g)==n*75 for g in groups)
 idx=np.stack(groups).T.ravel()
 assert len(set(idx))==300*n
 return np.split(idx,n)
def run_check(metadata,balance):
 tick=time.monotonic()
 folder=P/'frozen';rec=json.loads((folder/'locked.json').read_text())
 assert all(sha(P/k)==v for k,v in rec['files'].items())
 assert sha(P/'compare_sampling.md')==(P/'sampling.sha256').read_text().split()[0]
 src=load('E16.5');adj=sparse.load_npz(folder/'adjusted.npz');y=load('E18.5')
 s_zone=zones('E16.5',metadata);t_zone=zones('E18.5',metadata)
 label='equal' if balance else 'unstratified'
 out=P/label;out.mkdir(exist_ok=True)
 for d in range(12):
  seed=2026123200+d
  idx,=indices(s_zone,seed,1,balance);t,h=indices(t_zone,seed+100,2,balance)
  assert len(set(t)|set(h))==600
  initial=[];x=src[idx];mod=adj[idx]
  for policy in ['base','u20','pois']:
   j=seed+(3000 if policy=='u20'else 4000)
   initial.extend([(key,policy,digest(idx),post(policy,x,q,j).toarray()) for key,q in [('copy',x),('damped',mod)]])
  mu=np.asarray(y[np.r_[t,h]].sum(axis=0,dtype='f8')).ravel()/600
  scores=rowscore(d,initial,y[t].toarray(),y[h].toarray(),initial[0][3],mu,digest(t),digest(h))
  save(out/f'{d+1:02}.csv',scores)
  print(d+1,round(time.monotonic()-tick,1),scores[0]['invalid_anchors'],scores[0]['up'],scores[0]['dn'],[round(z['total'],2)for z in scores],flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1): run_check(sys.argv[1],bool(int(sys.argv[2])))
