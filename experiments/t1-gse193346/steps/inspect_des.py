"""Identify the directional hit behind the unusual DES movement in balanced draw 9."""
import numpy as np,csv,json
from threadpoolctl import threadpool_limits
from fit_ext import P,f,load
from sampling import indices,zones
from score_ext import de_block,digest,kit
from unittest.mock import patch
def main():
    meta=P/'C57BL6_metadata.csv.gz'
    ids,=indices(zones('E16.5',meta),2026123208,1,True)
    ii,jj=indices(zones('E18.5',meta),2026123308,2,True)
    x=load('E16.5')[ids].toarray(); y=load('E18.5')
    target=y[ii].toarray();high=y[jj].toarray()
    gnames=(P/'input/C57BL6/genes.txt').read_text().splitlines()
    par=np.load(P/'frozen/fit.npz'); coeff=json.loads((P/'beta.json').read_text())
    rec={r['predictor']:r for r in csv.DictReader((P/'check_equal/09.csv').open(encoding='utf-8-sig'))}
    assert rec['once']['sources']==digest(ids) and rec['once']['score_half']==digest(ii)
    stats=de_block(target,x);u,d=stats[:2]
    out={};ranks={}
    for model in ['once','avg','decay','twice','ceiling']:
        z=high if model=='ceiling' else f.correct_cells(x,par['group'][ids],par['c'],par['b'],np.array(coeff[model]))
        change=kit.pseudobulk(z)-kit.pseudobulk(x)
        rank=np.argsort(-change.astype(float))
        pos=rank[:len(u)];neg=rank[-len(d):]
        with patch.object(kit,'de_genes',lambda *args,**kwargs:stats): info=kit.de_score(z,target,x)
        assert abs(info['score']-float(rec[model]['des']))<1e-10
        hits=np.r_[np.intersect1d(pos,u),np.intersect1d(neg,d)]
        out[model]=dict(up=int(len(u)),down=int(len(d)),hits=[gnames[i] for i in hits],up_top9=[gnames[i]for i in rank[:9]],overlap=info['raw'],null=info['chance'],des_raw=info['score'],des_skill=float(rec[model]['des_skill']),total=float(rec[model]['total']))
        ranks[model]=rank
    out['observed_up']=[gnames[i]for i in u];out['observed_down']=[gnames[i]for i in d]
    print(out['once']['up_top9'],out['avg']['up_top9'],out['observed_up'],out['observed_down'])
    out['hit_rank_from_top']={gn:{m:int(np.where(rank==gnames.index(gn))[0][0]+1)for m,rank in ranks.items()}for gn in out['once']['hits']}
    print(out['hit_rank_from_top'])
    (P/'des_draw9.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
