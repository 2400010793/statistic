"""Check archived files and recompute summaries; no raw data or third-party packages."""
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ('copylast', 'global_cross', 'group_naive', 'group_cross')


def read(path):
    return json.loads(path.read_text())


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError(f'Summary mismatch: {actual} != {expected}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    hashes = read(HERE / 'artifact_hashes.json')
    for name, expected in hashes.items():
        actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        require(actual == expected, f'File hash mismatch: {name}')
    inputs = read(HERE / 'run_002/input_hashes.json')
    for name in ('run_experiment.py', 'protocol.md'):
        expected = inputs[f'analysis/report_preparation_20261210/damped_component_ablation/{name}']
        require(hashes[name] == expected, f'Original input hash mismatch: {name}')

    result = read(HERE / 'run_002/results.json')
    summary = read(HERE / 'run_002/summary.json')
    require(result['summary'] == summary, 'Embedded summary mismatch')
    records = result['records']
    indexed = {(r['fold'], r['pool'], r['arm']): r['metrics'] for r in records}
    require(len(records) == len(indexed) == 24, 'Expected 24 unique records')
    require(set(indexed) == set(itertools.product(range(2), range(3), ARMS)),
            'Incomplete four-arm design')
    for arm, metrics in summary['aggregates'].items():
        for name, values in metrics.items():
            raw = [indexed[f, p, arm][name] for f, p in itertools.product(range(2), range(3))]
            for key, operation in (('mean', mean), ('min', min), ('max', max)):
                close(operation(raw), values[key])

    for baseline, comparison in summary['comparisons'].items():
        improvements, equal_differences = [], []
        require(len(comparison['paired']) == 6, 'Expected six paired differences')
        require({(p['fold'], p['pool']) for p in comparison['paired']} ==
                set(itertools.product(range(2), range(3))), 'Incomplete paired design')
        for paired in comparison['paired']:
            fold, pool = paired['fold'], paired['pool']
            current, base = indexed[fold, pool, 'group_cross'], indexed[fold, pool, baseline]
            improvement = (base['fixed_within_rmse'] - current['fixed_within_rmse']) / base['fixed_within_rmse']
            close(improvement, paired['relative_rmse_improvement'])
            improvements.append(improvement)
            equal_differences.append(current['fixed_equal_rmse'] - base['fixed_equal_rmse'])
            for metric, delta in paired['differences'].items():
                close(current[metric] - base[metric], delta)
        wins = sum(value > 0 for value in improvements)
        close(mean(improvements), comparison['mean_relative_rmse_improvement'])
        close(mean(equal_differences), comparison['equal_weight_mean_rmse_difference'])
        require(wins == comparison['rmse_wins_out_of_6'], 'Win count mismatch')
        require((mean(improvements) >= .001 and wins >= 5) ==
                comparison['preregistered_component_criterion_met'], 'Decision mismatch')

    require(len(result['legacy_verification']) == 4, 'Expected four historical checks')
    require(all(error == 0 for row in result['legacy_verification']
                for error in row['absolute_errors'].values()), 'Historical check differs')
    require(all(result['input_preservation'].values()), 'Input preservation failed')
    require(summary['official_scores_generated'] is False, 'Unexpected official-score claim')
    print(f'PASS: {len(hashes)} archived file hashes; 24 records; all summaries and paired decisions.')
    print('Scope: saved-result consistency only; this does not rerun matrix evaluation or official scoring.')


if __name__ == '__main__':
    main()
