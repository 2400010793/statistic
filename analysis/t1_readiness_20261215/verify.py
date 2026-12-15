"""Audit saved arithmetic with the Python standard library. No raw data required."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def close(a,b):
    if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-13):
        raise ValueError(f'Numerical mismatch {a} vs {b}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=HERE.parents[1])
    root=p.parse_args().repo.resolve()
    if sys.flags.optimize: p.error('Run Python without -O')
    old=root/'analysis/report_preparation_20261210/damped_component_ablation'
    off=root/'experiments/t1-e125-20261126/official'
    from numerical_audit import audit
    difference=audit()
    print('PASS | Projection checks, original vs corrected. Maximum absolute changes:',
          difference['max_abs_difference'])
    for script in (off/'verify_scores.py',old/'verify_saved_results.py'):
        subprocess.run([sys.executable,str(script)],check=True)
    run=HERE/'run_002'
    r,f,s=[read(run/name) for name in ('results.json','fit.json','sensitivity.json')]
    for name,h in f['code'].items():
        assert file_hash(HERE/name)==h, name
    from audit_draws import expected
    # The published receipt is checked against the two historical manifests.
    # Rebuilding and hashing the actual seven arrays needs authorized inputs.
    assert read(HERE/'draw_hashes.json')==expected()
    for name,h in expected().items():
        if (run/name).exists():
            assert file_hash(run/name)==h
    assert r['fit_sha256']==file_hash(run/'fit.json')
    assert r['eval_script_sha256']==file_hash(HERE/'evaluate.py')
    assert s['frozen_plan']==file_hash(HERE/'sensitivity_plan.md')
    assert s['archived_design']==file_hash(old/'run_002/frozen_design.npz')
    assert s['main_results']==file_hash(run/'results.json')
    assert s['frozen_partition_hash']==file_hash(run/'partitions_frozen.json')
    assert read(run/'partitions_frozen.json')['code_sha']==file_hash(HERE/'sensitivity.py')
    records=r['records']
    arms=f['steps']
    seeds=f['source_seeds']
    by={(x['arm'],x['seed']):x for x in records}
    assert len(by)==len(records)==48 and len(arms)==4 and len(set(seeds))==12
    w=r['target']['weights']
    counts=f['counts']['E9.5']
    for record in records:
        mse=record['group_mse']
        close(math.sqrt(sum(a*b for a,b in zip(w,mse))),record['within'])
        close(math.sqrt(mean(mse)),record['equal'])
        close(mean(record['mmd_batches']),record['mmd2'])
    for arm in arms:
        for name,val in r['metrics'][arm].items():
            close(mean(by[arm,seed][name] for seed in seeds),val)
        risk=r['risk'][arm]
        variance=f['full_source_variance'][arm]
        residual=sum(a*b for a,b in zip(w,risk['full_group_mse']))
        close(residual,risk['residual_mse'])
        for size,d in risk['sizes'].items():
            q=d['quotas']
            assert sum(q)==int(size) and all(0<n<=N for n,N in zip(q,counts))
            sampling=sum(p*(1/n-1/N)*v for p,n,N,v in zip(w,q,counts,variance))
            close(sampling,d['sampling_mse'])
            close(math.sqrt(sampling+residual),d['root_expected_mse'])
            close(sampling/(sampling+residual),d['share'])
            if size=='2000':
                close(sampling+residual,s['base_risks'][arm]['total'])
    for name,data in r['comparisons'].items():
        arm,base=name.removesuffix('_equal').split('_vs_')
        key='equal' if name.endswith('_equal') else 'within'
        delta=[1-by[arm,j][key]/by[base,j][key] for j in seeds]
        close(mean(delta),data['mean'])
        assert sum(x>0 for x in delta)==data['wins']
    gain=r['comparisons']['forward_vs_copy']
    assert (gain['mean']>=.001 and gain['wins']>=10 and
            r['metrics']['forward']['within']<r['metrics']['reverse']['within'])==r['decision']['fixed_small_step_supported']
    dd=s['base_risks']
    close((dd['copy']['sampling']-dd['forward']['sampling'])/(dd['copy']['total']-dd['forward']['total']),
          s['mean_gain_decomposition']['sampling_share_of_gain'])
    assert len(s['partitions'])==9
    for row in s['partitions']:
        assert row['status']=='ok'
        for m in (0,1):
            a,b=row['by_arm']['forward'],row['by_arm']['copy']
            close(mean(1-x[m]/y[m] for x,y in zip(a[:-1],b[:-1])),row['mean_gain'][m])
            close(1-a[-1][m]/b[-1][m],row['full_gain'][m])
    print('PASS | 48 early-only records, 4 sample sizes, 9 evaluation partitions, analytic risk decomposition.')

    mix=read(run/'direction_frozen.json')
    dirs=read(run/'direction_results.json')
    assert mix['fit_sha256']==file_hash(run/'fit.json')
    for name,h in mix['code'].items():
        assert file_hash(HERE/name)==h
    for name,src in [('freeze_sha','direction_frozen.json'),('main_sha','results.json'),
                     ('partition_sha','partitions_frozen.json')]:
        assert dirs[name]==file_hash(run/src)
    assert dirs['target_sha']==r['target']['sha256']
    assert mix['arms']['group']['digest']==f['arm_digests']['forward']
    assert mix['arms']['copy']['digest']==f['arm_digests']['copy']
    err=0.
    for j,b in enumerate(mix['budget']):
        close(b,min(mix['arms'][a]['rms'][j] for a in ['group','shared','pooled']))
        for arm,weights in mix['mixes'].items():
            assert 0 <= weights[j] <= 1
            err=max(err,abs(b-mix['arms']['matched_'+arm]['rms'][j]))
    close(err,dirs['max_group_rms_difference_from_budget'])
    assert err < 1e-6
    scores={(x['arm'],x['seed']):x for x in dirs['records']}
    assert len(scores)==len(dirs['records'])==84
    for (arm,j),row in scores.items():
        close(row['within']**2,sum(a*b for a,b in zip(w,row['group_mse'])))
        close(row['equal']**2,mean(row['group_mse']))
        if arm in ('copy','group'):
            for k in dirs['metrics'][arm]:
                close(row[k],by['copy' if arm=='copy' else 'forward',j][k])
    for a,items in dirs['metrics'].items():
        for name,v in items.items():
            close(mean(scores[a,j][name] for j in seeds),v)
    for name,data in dirs['comparisons'].items():
        a,b=name.split('_vs_')
        gains=[1-scores[a,j]['within']/scores[b,j]['within'] for j in seeds]
        full=1-dirs['full'][a]['within']/dirs['full'][b]['within']
        close(mean(gains),data['mean'])
        close(full,data['full_gain'])
        wins=sum(x>0 for x in gains)
        assert wins==data['wins'] and (mean(gains)>=.001 and wins>=10 and full>0)==data['passes']
    assert len(dirs['partitions'])==9
    for part in dirs['partitions']:
        for i,measure in enumerate(('weighted_gain','equal_gain')):
            a,b=[part['by_arm'][n] for n in ('matched_group','matched_shared')]
            close(mean(1-x[i]/y[i] for x,y in zip(a[:-1],b[:-1])),part[measure])
            close(1-a[-1][i]/b[-1][i],part['full_gain'][i])
    print('PASS | Direction control, 84 records, group budgets, 9 evaluation partitions.')

    nn=root/'analysis/independent_review_20261126/two_step_rollout_v2'
    neural=read(nn/'results.json')
    for arm in ('single_step','two_step'):
        logs=[e for e in neural['records'] if e['arm']==arm]
        assert len(logs)==4
        close(mean(e['future_hold']['ess_rows'] for e in logs),neural['decision']['future_mean_ess'][arm])
        for phase in ('early','late','two'):
            for name,value in neural['aggregates'][arm][phase].items():
                avg=mean(mean(x['metrics'][name] for x in e['observed'] if x['phase']==phase) for e in logs)
                close(avg,value)
    print('PASS | Archived neural model averages and future source ESS. No hidden-target rescoring.')


if __name__=='__main__':
    main()
