"""Rebuild all three central comparisons offline, starting with the three authorized stages."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REFERENCE = HERE/'run_002'
OLD = Path('analysis/report_preparation_20261210/damped_component_ablation')
HIST = Path('analysis/results/p3_preparation/damped_group_forecast')
OFF = Path('experiments/t1-e125-20261126')


def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)],check=True)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def same_fields(first,second,keys):
    return {key:first[key]==second[key] for key in keys}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path,help='Directory containing raw/T1 and p3/T1')
    p.add_argument('--out',required=True,type=Path,help='A new directory for all rerun outputs')
    p.add_argument('--repo',type=Path,default=HERE.parents[1],help='Top of the course kit or repository')
    p.add_argument('--reference',type=Path,help='Optional older h5ad pair for direct matrix comparison')
    args=p.parse_args()
    root,out,data=args.repo.resolve(),args.out.resolve(),args.data.resolve()
    if sys.flags.optimize: p.error('Run without -O. Upstream numerical checks require assertions.')
    if out.exists(): p.error('Output exists. Select a new path.')
    for name in ('results.json','sensitivity.json','direction_results.json'):
        if not (REFERENCE/name).is_file():
            p.error('Missing saved comparison: '+str(REFERENCE/name))
    run(HERE/'verify.py','--repo',root)
    t0=time.monotonic()
    for line in (root/OFF/'raw_data.sha256').read_text().splitlines():
        h,rel=line.split()
        path=data/Path(rel).relative_to('data')
        if not path.is_file() or digest(path)!=h:
            p.error('Missing or changed authorized input: '+str(path))
    out.mkdir(parents=True)
    panel=root/'panels/T1__val.genes.txt'
    run(root/OFF/'official/verify_scores.py')
    run(root/OLD/'verify_saved_results.py')
    run(root/OFF/'reproduce_damped_group.py','--data-root',data,'--output-dir',out/'official_pair',
        *(['--reference-dir',args.reference.resolve()] if args.reference else []))
    pair=load(out/'official_pair/reproduction.json')
    checks={'pair_file_hashes':{name:info['sha256']==load(root/OFF/f'official/{name}.json')['sha256']
                                for name,info in pair['outputs'].items()}}
    # A self-contained temporary layout lets the unmodified Dec 10 script find its inputs.
    # The raw data directory is linked only inside the temporary directory and never copied.
    with TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)
        (stage/'data').symlink_to(data,target_is_directory=True)
        (stage/'panels').symlink_to(root/'panels',target_is_directory=True)
        (stage/OLD).mkdir(parents=True)
        (stage/HIST).mkdir(parents=True)
        for name in ('run_experiment.py','protocol.md'):
            shutil.copy2(root/OLD/name,stage/OLD/name)
        shutil.copy2(root/HIST/'results.json',stage/HIST/'results.json')
        for name in ('copylast_E12.5.h5ad','damped_group_E12.5.h5ad'):
            shutil.copy2(out/'official_pair'/name,stage/HIST/name)
        run(stage/OLD/'run_experiment.py','--output-dir',out/'calibration')
    checks['calibration']=same_fields(load(root/OLD/'run_002/results.json'),load(out/'calibration/results.json'),
                                      ('records','summary','legacy_verification','input_preservation'))
    early=out/'early'
    run(HERE/'fit.py','--early',data/'raw/T1','--panel',panel,'--out',early)
    control_args=['--out',early,'--panel',panel,'--early',data/'raw/T1']
    run(HERE/'direction.py','freeze',*control_args)
    run(HERE/'evaluate.py','--target',data/'p3/T1/E10.5_RNA.h5ad','--panel',panel,'--out',early)
    run(HERE/'sensitivity.py','--data',data,'--panel',panel,'--ablation',out/'calibration','--out',early)
    run(HERE/'direction.py','score',*control_args,'--target',data/'p3/T1/E10.5_RNA.h5ad')
    run(HERE/'audit_draws.py','--early-output',early,'--save',out/'draw_hashes.json')
    checks['early']=same_fields(load(REFERENCE/'results.json'),load(early/'results.json'),
                                ('records','metrics','comparisons','decision','risk','target','leave_k_out_gain_mean'))
    checks['sensitivity']=same_fields(load(REFERENCE/'sensitivity.json'),load(early/'sensitivity.json'),
                               ('partitions','mean_gain_decomposition','calibrated_diagnostic','direct_dense_max_errors'))
    checks['direction']=same_fields(load(REFERENCE/'direction_results.json'),load(early/'direction_results.json'),
                               ('records','metrics','comparisons','full','partitions','max_group_rms_difference_from_budget'))
    success=all(all(v.values()) for v in checks.values())
    report=dict(all_exact=success,checks=checks,elapsed_seconds=round(time.monotonic()-t0,2),
                details='No server evaluation. File hashes, recorded summaries and numerical results only.')
    (out/'replay_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not success: raise SystemExit('Differences found. Inspect replay_check.json, versions and numerical backend.')


if __name__=='__main__':
    main()
