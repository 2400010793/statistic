"""Rebuild both studies from the early stages, evaluate, compare to committed references."""
import argparse
from pathlib import Path
from subprocess import run
import sys
from time import monotonic
from summarize import digest, read, save, csv_read

HERE=Path(__file__).resolve().parent
CLOCK=HERE.parent/'t1_clock_transfer_20261215'
REFERENCE=HERE/'run_001'
FILES=('freeze.json','records.csv','models.csv','summary.json','allocation_freeze.json',
       'allocation_records.csv','allocation_summary.json')


def execute(folder,script,out,*opts):
    print('Running',folder.name,script,*opts[:1],flush=True)
    run([sys.executable,'-B','-u',str(folder/(script+'.py')),*map(str,opts),'--out',str(out)],
        cwd=folder,check=True)


def compare(out):
    diffs={}
    for name in ('records.csv','allocation_records.csv'):
        orig=csv_read(REFERENCE/name)
        fresh=csv_read(out/name)
        assert len(orig)==len(fresh)
        err={}
        for a,b in zip(orig,fresh):
            assert set(a)==set(b)
            for col,u in a.items():
                v=b[col]
                if isinstance(u,str) or col=='seed':
                    assert u==v
                elif u is None or v is None:
                    if u!=v:err[col]=None
                elif err.get(col,0) is not None:
                    err[col]=max(err.get(col,0),abs(u-v))
        diffs[name]={k:v for k,v in err.items() if v!=0}
    return diffs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--panel',type=Path,default=HERE.parents[1]/'panels'/'T1__val.genes.txt')
    p.add_argument('--out',type=Path,required=True,help='A new, local output directory')
    p.add_argument('--clock',type=Path,help='Optional output of the clock replay. Only early caches are read.')
    p.add_argument('--backend',choices=['numpy','accelerate'],default='numpy')
    p.add_argument('--strict',action='store_true',help='Also require byte-identical output files and manifests')
    args=p.parse_args()
    if not __debug__ or sys.flags.optimize:raise RuntimeError('Assertions required')
    start=monotonic()
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    out=root/'results'
    panel=args.panel.resolve()
    data=args.data.resolve()
    early=data/'raw'/'T1'
    x8=early/'E8.5_RNA.h5ad'
    x9=early/'E9.5_RNA.h5ad'
    target=data/'p3'/'T1'/'E10.5_RNA.h5ad'
    config=read(CLOCK/'run_001'/'freeze.json')
    for path in (panel,x8,x9):
        if digest(path)!=config['inputs'][path.name]:raise ValueError('Input mismatch '+path.name)
    if args.clock:
        cache=args.clock.resolve()
    else:
        cache=root/'early_only'
        for script,opts,flag,infile in [('fit',[],'early',early),('sensitivity',['fit'],'early',early),
                      ('coarse',['fit'],'stage8',x8),('stress',['fit'],'stage8',x8)]:
            execute(CLOCK,script,cache,*opts,'--panel',panel,'--'+flag,infile)
    execute(HERE,'fit',out,'--clock',cache,'--early',early,'--panel',panel)
    execute(HERE,'allocation_fit',out,'--early',early,'--panel',panel)
    print('Both prediction processes terminated. Evaluation starts now.',flush=True)
    eval_args=['--panel',panel,'--source',x9,'--target',target]
    execute(HERE,'means',out,*eval_args)
    for space in ('pca','gene'):
        execute(HERE,'evaluate',out,'--space',space,'--backend',
                'numpy' if space=='pca' else args.backend,*eval_args)
    execute(HERE,'summarize',out)
    execute(HERE,'allocation_eval',out,'--backend',args.backend,*eval_args)
    execute(HERE,'verify',out,'--recomputed')
    exact={name:digest(out/name)==digest(REFERENCE/name) for name in FILES}
    diffs=compare(out)
    same={name:read(out/name)['counts_out_of_five']==read(REFERENCE/name)['counts_out_of_five']
          for name in ('summary.json','allocation_summary.json')}
    status=dict(identical_files=exact,internal_checks=True,identical_gate_counts=same,
         nonzero_max_abs_differences=diffs,all_exact=all(exact.values()),
         seconds=round(monotonic()-start,2),clock_cache_supplied=bool(args.clock))
    save(root/'replay_check.json',status)
    print(status,flush=True)
    if not all(same.values()) or (args.strict and not status['all_exact']):
        raise SystemExit('Review non-matching results in the output folder.')


if __name__=='__main__':main()
