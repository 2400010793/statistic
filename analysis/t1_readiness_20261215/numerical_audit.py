"""Explain the projection-only correction by comparing the two saved rounds."""
import json
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def audit(root=HERE):
    u,v=[root/name for name in ('run_001','run_002')]
    first,second=[read(f/'results.json') for f in (u,v)]
    f,g=[read(p/'fit.json') for p in (u,v)]
    checks={}
    for label in ('input_hashes','source_seeds','group_seed','arm_digests','counts','full_source_variance'):
        checks[label]=f[label]==g[label]
    checks['same_sampling']=f['frozen_hashes']['sampling.npz']==g['frozen_hashes']['sampling.npz']
    for label in ('target','evaluation_sha256','risk','decision','comparisons','paired_group_mse_gain'):
        checks[label]=first[label]==second[label]
    hashes=read(u/'direction_frozen.json')['code']
    hashes.update(f['code'])
    checks['first_code']=all(sha256((u/'implementation'/n).read_bytes()).hexdigest()==h for n,h in hashes.items())
    checks['first_frozen_controls']=read(u/'direction_frozen.json')['arms']==read(v/'direction_frozen.json')['arms']
    for name in ('mean_gain_decomposition','partitions','calibrated_diagnostic'):
        checks[name]=read(u/'sensitivity.json')[name]==read(v/'sensitivity.json')[name]
    assert all(checks.values()),checks
    diffs={name:max(abs(a[name]-b[name]) for a,b in zip(first['records'],second['records']))
           for name in ('within','equal','pooled','cosine','mmd2','cov_rel','rms_edit')}
    assert not any(diffs[k] for k in ('within','equal','pooled','cosine','rms_edit'))
    return dict(same=checks,max_abs_difference=diffs,
        explanation='run_001 stopped during the direction control: the saved source projection '
        'used strided randomized PCA components whereas the reloaded projection used contiguous storage. '
        'run_002 uses the same contiguous layout and centering calculation for the two samples. '
        'No change to fitting, sample selection, predictions, thresholds or scoring definitions.')


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
