"""Run all selections before loading E10.5. Use a fresh output folder, inside or outside the project."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

HERE=Path(__file__).resolve().parent
REFERENCE=HERE/'run_001'


def hash_file(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path,help='Path to the challenge data directory')
    parser.add_argument('--out',required=True,type=Path,help='Destination must not exist')
    parser.add_argument('--panel',type=Path,default=HERE.parents[1]/'panels'/'T1__val.genes.txt')
    parser.add_argument('--strict',action='store_true',help='Require byte-identical JSON and array archives')
    args=parser.parse_args()
    if not __debug__ or sys.flags.optimize:raise RuntimeError('Disable Python -O for validation.')
    out=args.out.resolve()
    if out.exists():raise FileExistsError(out)
    panel=args.panel.resolve()
    data=args.data.resolve()
    early=data/'raw'/'T1'
    x8=early/'E8.5_RNA.h5ad'
    x9=early/'E9.5_RNA.h5ad'
    target=data/'p3'/'T1'/'E10.5_RNA.h5ad'
    config=json.loads((REFERENCE/'freeze.json').read_text(encoding='utf-8'))
    for path in (panel,x8,x9):
        if hash_file(path)!=config['inputs'][path.name]:raise ValueError('Input mismatch '+path.name)
    job=[('fit',[],'early',early),('sensitivity',['fit'],'early',early),
         ('coarse',['fit'],'stage8',x8),('stress',['fit'],'stage8',x8)]
    evaluate=[('evaluate',[],True),('mechanism',[],True),('sensitivity',['evaluate'],False),
              ('coarse',['evaluate'],True),('stress',['evaluate'],False),('pair_check',[],False)]
    started=monotonic()
    def execute(script,args):
        print('Running',script,*args[:1],flush=True)
        subprocess.run([sys.executable,'-B','-u',str(HERE/(script+'.py')),*map(str,args),'--out',str(out)],
            cwd=HERE,check=True)
    for script,opts,flag,infile in job:
        execute(script,[*opts,'--panel',panel,'--'+flag,infile])
    print('All selection processes stopped. Checking target input.',flush=True)
    rr=json.loads((REFERENCE/'results.json').read_text(encoding='utf-8'))
    if hash_file(target)!=rr['target_hash']:raise ValueError('Target input mismatch.')
    for script,opts,need_source in evaluate:
        flags=[*opts,'--panel',panel,'--target',target]
        if need_source:flags+=['--source',x9]
        execute(script,flags)
    execute('geometry',[])
    execute('verify',[])
    files=sorted(p.name for p in REFERENCE.glob('*.json') if p.name not in ('replay_check.json','checks.json'))
    exact={name:hash_file(out/name)==hash_file(REFERENCE/name) for name in files}
    extra={name:hash_file(out/name)==expected for name,expected in config['frozen'].items()}
    extra['eval_design.npz']=hash_file(out/'eval_design.npz')==rr['eval_design']
    status=dict(identical_json=exact,identical_core_arrays=extra,internal_verification=True,
                all_exact=all([*exact.values(),*extra.values()]),seconds=round(monotonic()-started,2))
    (out/'replay_check.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(status,indent=2))
    if args.strict and not status['all_exact']:raise SystemExit('Inspect differing artifacts in the output folder.')


if __name__=='__main__':main()
