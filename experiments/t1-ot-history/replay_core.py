"""Run four archived training scripts outside the archive. No network or scoring."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STEPS = [
    ('fit_initial_t1.py', 4),
    ('fit_updated_t1.py', 4),
    ('fit_neural_transport_t1.py', 4),
    ('fit_decoder_t1.py', 1),
]

def sha256(p):
    digest = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Folder with the two original T1 RNA inputs')
    parser.add_argument('--out', type=Path, required=True, help='A new folder outside this archive')
    args = parser.parse_args()
    expected = json.loads((ROOT / 'replay_comparison.json').read_text(encoding='utf-8'))
    out = args.out.expanduser().resolve()
    data = args.data.expanduser().resolve()
    if out == ROOT or ROOT in out.parents or out == data or data in out.parents or out.exists():
        parser.error('Choose an unused output folder outside the archive and data directories.')
    inputs = {}
    for rel, digest in expected['raw'].items():
        src = data / Path(rel).name if rel.startswith('data/') else ROOT / rel
        if not src.is_file() or sha256(src) != digest:
            parser.error(f'Unexpected or absent input: {src.name}. See replay_comparison.json')
        inputs[rel] = src
    for file, _ in STEPS:
        rel = 'analysis/scripts/' + file
        if sha256(ROOT / rel) != expected['scripts'][rel]:
            parser.error(f'Archived script changed: {file}')
        inputs[rel] = ROOT / rel
    out.mkdir(parents=True, exist_ok=False)
    for rel, src in inputs.items():
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel.startswith('data/'):
            try:
                target.symlink_to(src)
                continue
            except OSError:
                pass
        shutil.copyfile(src, target)
    for file, threads in STEPS:
        env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
                   MPLCONFIGDIR=str(out / 'mpl'), PYTHONDONTWRITEBYTECODE='1')
        print(f"{file} (OPENBLAS_NUM_THREADS={threads}, OMP_NUM_THREADS={threads})", flush=True)
        log = out / (file + '.log')
        with log.open('wb') as dest:
            job = subprocess.run([sys.executable, str(out / 'analysis/scripts' / file)],
                                 cwd=out, env=env, stdout=dest, stderr=subprocess.STDOUT)
        if job.returncode:
            raise SystemExit(f'{file} failed. See {log}')
    compared = {}
    for rel, detail in expected['outputs'].items():
        actual = sha256(out / rel)
        golden = detail['archived_sha256']
        compared[rel] = {'expected': golden, 'observed': actual, 'identical': actual == golden}
        print('MATCH' if actual == golden else 'DIFF ', Path(rel).name)
    (out / 'checks.json').write_text(json.dumps(compared, indent=2) + '\n', encoding='utf-8')
    if any(not t['identical'] for t in compared.values()):
        raise SystemExit('File hashes differ. Check the environment and compare matrix values separately. No new score was computed.')
    print('All 7 files match the original submission hashes. No new score was computed.')

if __name__ == '__main__':
    main()
