"""Check saved official score arithmetic; no network, raw data or API key needed."""
import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = {'de_score': '0.25', 'de_direction': '0.25', 'mmd_u': '0.30', 'variogram': '0.20'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions-dir', type=Path,
                        help='Optionally verify both h5ad file hashes in the published prediction directory.')
    args = parser.parse_args()
    scores = {name: json.loads((HERE / (name + '.json')).read_text())
              for name in ['copylast', 'damped_group']}
    comparison = json.loads((HERE / 'comparison.json').read_text())
    for name, record in scores.items():
        assert record['bundle_key'] == 'T1:test' and record['status'] == 'scored'
        total = sum(Decimal(WEIGHTS[k]) * Decimal(str(record['metrics'][k])) for k in WEIGHTS)
        # Components and headline are rounded separately to four decimals by the server.
        assert abs(total - Decimal(str(record['headline']))) <= Decimal('0.0001')
        assert record['id'] == comparison[name + '_submission_id']
        if args.predictions_dir:
            path = args.predictions_dir / record['filename']
            with path.open('rb') as handle:
                digest = hashlib.file_digest(handle, 'sha256').hexdigest()
            assert digest == record['sha256'], f'File hash mismatch: {path.name}'
        print(f"{name}: headline={record['headline']:.4f}; weighted rounded components={total}")
    for key in ['headline', *WEIGHTS]:
        values = {name: record['headline'] if key == 'headline' else record['metrics'][key]
                  for name, record in scores.items()}
        delta = Decimal(str(values['damped_group'])) - Decimal(str(values['copylast']))
        expected = comparison['metrics'][key]
        assert values['copylast'] == expected['copylast']
        assert values['damped_group'] == expected['damped_group']
        assert delta == Decimal(str(expected['difference']))
        print(f'{key}: paired difference={delta:+.4f}')
    print('PASS: saved score arithmetic verified. This does not rerun the hidden scorer.')


if __name__ == '__main__':
    main()
