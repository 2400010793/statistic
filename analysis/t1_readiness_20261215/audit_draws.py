"""Compare locally regenerated private arrays to hashes, without distributing their contents."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def expected():
    fit=json.loads((HERE/'run_002/fit.json').read_text())
    result=json.loads((HERE/'run_002/results.json').read_text())
    return {**fit['frozen_hashes'],'evaluation.npz':result['evaluation_sha256']}


def hashes(folder):
    compare={}
    for name,sha in expected().items():
        with (folder/name).open('rb') as stream:
            compare[name]=hashlib.file_digest(stream,'sha256').hexdigest()
    return compare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--early-output',type=Path,required=True)
    p.add_argument('--save',type=Path)
    args=p.parse_args()
    actual=hashes(args.early_output)
    if actual!=expected():raise ValueError('Regenerated array hashes differ from the original fit or score run.')
    if args.save:
        with args.save.open('x',encoding='utf-8') as f:
            f.write(json.dumps(actual,indent=2)+'\n')
    print('PASS |',len(actual),'regenerated local archives match their recorded hashes.')


if __name__=='__main__':main()
