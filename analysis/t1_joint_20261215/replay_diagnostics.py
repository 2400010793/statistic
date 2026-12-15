"""Optional second pass. Add diagnostics to a locally recreated set of frozen predictions."""
import argparse
from pathlib import Path
from time import monotonic
from replay import execute, HERE, REFERENCE
from summarize import digest, save

EXTRA=('paired.csv','boundary_freeze.json','boundary_counts.json','boundary_records.csv',
       'boundary_summary.json','exceptions.json','mixture_records.csv','mixture_summary.json',
       'profile_freeze.json','profile_records.csv','profile_summary.json')


def main():
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path,help='Same replay root as for replay.py')
    p.add_argument('--panel',type=Path,default=HERE.parents[1]/'panels'/'T1__val.genes.txt')
    p.add_argument('--backend',choices=['numpy','accelerate'],default='numpy')
    p.add_argument('--strict',action='store_true')
    a=p.parse_args()
    start=monotonic()
    data=a.data.resolve()
    panel=a.panel.resolve()
    early=data/'raw'/'T1'
    source=early/'E9.5_RNA.h5ad'
    target=data/'p3'/'T1'/'E10.5_RNA.h5ad'
    root=a.out.resolve()
    folder=root/'results'
    if not (folder/'private').is_dir():p.error('Rebuild the core experiment with replay.py first.')
    for name in EXTRA:
        if (folder/name).exists():raise FileExistsError(folder/name)
    # Both of the extra fit jobs are early-only. Their input manifests are verified on disk.
    execute(HERE,'boundaries',folder,'fit','--panel',panel,'--early',early)
    execute(HERE,'profile_fit',folder,'--panel',panel,'--source',source)
    print('Diagnostic partitions and profile selection frozen.',flush=True)
    opts=['--panel',panel,'--source',source,'--target',target]
    execute(HERE,'boundaries',folder,'score',*opts)
    execute(HERE,'exceptions',folder,*opts)
    execute(HERE,'mixture',folder,'--backend',a.backend,*opts)
    execute(HERE,'profile_eval',folder,'--backend',a.backend,*opts)
    execute(HERE,'contrasts',folder)
    execute(HERE,'verify_diagnostics',folder)
    exact={name:digest(folder/name)==digest(REFERENCE/name) for name in EXTRA}
    status=dict(identical_files=exact,internal_checks=True,all_exact=all(exact.values()),
                seconds=round(monotonic()-start,2))
    save(root/'diagnostic_check.json',status)
    print(status,flush=True)
    if a.strict and not status['all_exact']:raise SystemExit('Check the differing files for numeric or library differences.')


if __name__=='__main__':main()
