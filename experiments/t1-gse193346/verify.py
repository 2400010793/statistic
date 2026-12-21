"""Verify the four GSE193346 count matrices and replay archived summaries."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'input' / 'C57BL6'
SIZES = {'E14.5': 821, 'E15.5': 1733, 'E16.5': 1098, 'E18.5': 1454}


def check(ok, name):
    if not ok:
        raise ValueError(f'Failed check: {name}')


def verify():
    record = json.loads((DATA / 'record.json').read_text(encoding='utf-8'))
    genes = (DATA / 'genes.txt').read_bytes()
    check(len(set(genes.splitlines())) == len(genes.splitlines()) == 30976, 'genes')
    check(hashlib.sha256(genes).hexdigest() == record['genes_sha256'], 'gene order')
    check(set(record['verified_stages']) == set(SIZES), 'stages')
    for age, n in SIZES.items():
        ref = record['verified_stages'][age]
        matrix = sparse.load_npz(DATA / f'{age}.npz')
        check(matrix.format == 'csr' and matrix.has_canonical_format, age)
        check(matrix.shape == (n, 30976) and n == ref['rows'], age)
        v = matrix.data
        check(np.isfinite(v).all() and (v > 0).all() and (v == np.round(v)).all(), age)
        h = hashlib.sha256()
        for arr in (matrix.indptr, matrix.indices, v):
            h.update(arr.tobytes())
        check(h.hexdigest() == ref['count_array_sha256'], age + ' count hash')
        print(age, matrix.shape, 'OK', flush=True)
    with tempfile.TemporaryDirectory() as temp:
        for name in ['E18_external', 'steps']:
            folder = ROOT / name
            check(json.loads((folder / 'evidence' / 'record.json').read_text()) == record, name)
            out = Path(temp) / name
            subprocess.run([sys.executable, 'summary.py', str(out)], cwd=folder,
                           stdout=subprocess.DEVNULL, check=True)
            results = list((folder / 'results').glob('*.csv'))
            check(len(results) == len(list(out.glob('*.csv'))) > 0, name)
            for result in results:
                check((out / result.name).read_bytes() == result.read_bytes(), result.name)
            print(name, len(results), 'CSV summaries matched')


if __name__ == '__main__':
    verify()
