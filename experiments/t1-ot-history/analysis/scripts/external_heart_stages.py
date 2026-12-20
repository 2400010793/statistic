"""Verify the WT publisher files and split counts by stage without using annotations."""
from pathlib import Path
from collections import Counter
import gzip
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/external/GSE126128'
OUT = ROOT / 'analysis/results/external_heart_holdout'
STAGES = ['E7.75', 'E8.25', 'E9.25']


def digest(path, algorithm='sha256'):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def prepare():
    release = json.loads((DATA / 'dataset.json').read_text())
    inputs = {}
    for name, key in [('meta.tsv','outMeta'), ('exprMatrix.tsv.gz','outMatrix')]:
        path = DATA / name
        info = release['fileVersions'][key]
        assert path.stat().st_size == info['size'] and digest(path, 'md5').startswith(info['md5'])
        inputs[name] = digest(path)

    meta = pd.read_csv(DATA / 'meta.tsv', sep='\t', usecols=['Cell','Time Point']).set_index('Cell')
    assert meta.index.is_unique and set(meta['Time Point']) == set(STAGES)
    with gzip.open(DATA / 'exprMatrix.tsv.gz', 'rt') as handle:
        ids = handle.readline().rstrip().split('\t')[1:]
        assert len(ids) == len(set(ids)) == len(meta) and set(ids) == set(meta.index)
        stages = meta.loc[ids, 'Time Point'].to_numpy()
        genes, columns, counts, offsets = [], [], [], [0]
        for line in handle:
            gene, values = line.split('\t', 1)
            row = np.fromstring(values, sep='\t', dtype=np.int32)
            assert len(row) == len(ids) and row.min() >= 0
            ix = np.flatnonzero(row)
            columns.append(ix.astype(np.int32))
            counts.append(row[ix])
            offsets.append(offsets[-1]+len(ix))
            genes.append(gene)
    assert len(set(genes)) == len(genes)
    matrix = sparse.csr_matrix((np.concatenate(counts), np.concatenate(columns), offsets),
                               shape=(len(genes), len(ids))).T.tocsr()
    for stage in STAGES:
        sparse.save_npz(DATA / f'{stage}.npz', matrix[stages == stage])
    (DATA / 'genes.txt').write_text('\n'.join(genes)+'\n')
    audit = {'inputs_sha256':inputs, 'release_fingerprint':release['md5'],
             'stages':dict(Counter(stages)), 'raw_features':len(genes), 'only_metadata_used':['Cell','Time Point']}
    (OUT / 'data_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)


def load_stage(stage, panel=None):
    counts = sparse.load_npz(DATA / f'{stage}.npz').astype(np.float32)
    if panel is not None:
        counts = counts[:,panel]
    totals = np.asarray(counts.sum(1)).ravel()
    assert min(totals) > 0
    norm = counts.multiply((10000./totals)[:,None]).tocsr()
    np.log1p(norm.data,out=norm.data)
    return norm


if __name__ == '__main__':
    prepare()
