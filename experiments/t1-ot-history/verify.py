"""Offline consistency checks. Reads the published records, never trains or submits."""
from pathlib import Path
from collections import Counter
from decimal import Decimal
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
METRICS = ('de_score', 'de_direction', 'mmd_u', 'variogram')

def check(condition, label):
    if not condition:
        raise ValueError(label)

def digest(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()

def table(rel):
    with (ROOT / rel).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def load(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'), parse_float=Decimal)

def run():
    lines = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    checked = set()
    for line in lines:
        expected, rel = line.split('  ', 1)
        check(rel not in checked and ROOT in (ROOT / rel).resolve().parents, rel)
        check(digest(rel) == expected, rel)
        checked.add(rel)
    origins = table('sources.csv')
    check(len({r['file'] for r in origins}) == len(origins), 'repeated source')
    for r in origins:
        check(r['file'] in checked and digest(r['file']) == r['shared_sha256'], r['file'])
        same = r['source_sha256'] == r['shared_sha256']
        check(same == (r['copy'] == 'verbatim'), r['file'])
        check(re.fullmatch('[0-9a-f]{64}', r['source_sha256']), r['file'])
        if r['file'].endswith(('.py', '.png')):
            check(same, 'expected original code or figure')
    print(f"{len(origins)} source records, {sum(r['copy']=='verbatim' for r in origins)} unchanged")
    rows = table('p2_scores.csv')
    candidates = load('candidates.json')
    index = {x['name']: x for x in candidates}
    check(len(index) == len(candidates) == 36, 'candidate count')
    tally = Counter(c['status'] for c in candidates)
    check(tally == {'officially_scored': 19, 'local_candidate_unscored': 17}, 'statuses')
    for c in candidates:
        key = c['name']
        check(c['script'] in checked, key)
        m = load('analysis/results/' + c['round'] + '/run_manifest.json')
        artifact = m['files'][key]
        check(artifact['sha256'] == c['sha256'], key + ' manifest')
        if isinstance(m.get('script_sha256'), str):
            check(m['script_sha256'] == digest(c['script']), key + ' script')
        check((c['headline'] is None) == (c['status']=='local_candidate_unscored'), key)
    score = {}
    for row in rows:
        k = row['model'].split()[2]
        r = load(f'scores/{k}.json')
        check(k not in score and r['model'] == row['model'] and r['scored_at'] == row['scored_at_utc'], k)
        check((r['task'],r['phase'],r['split'],r['status'])==('T1','p2','val','scored'), k)
        check(r['filename'] == Path(index[k]['artifact']).name, k + ' file')
        check(r['sha256'] == index[k]['sha256'] and r['headline'] == index[k]['headline'], k)
        check(r['headline'] == Decimal(row['headline']), k + ' score')
        check(r['metrics']=={met: Decimal(row[met]) for met in METRICS}, k + ' metrics')
        score[k]=r
    check(set(score)=={k for k,v in index.items() if v['headline'] is not None}, 'scored candidates')
    check(set(score)=={p.stem for p in (ROOT/'scores').glob('*.json')}, 'receipt files')
    print('36 manifests, 19 official receipts with four metrics, 17 unscored candidates')
    for before,after,diff in [
        ('neural_ot','neural_ot_growth','-1.6422'),
        ('neural_ot','neural_ot_decode','1.8854'),
        ('neural_ot_decode','moving_ot_debiased','-0.6713'),
        ('neural_expanded_protected_axis','neural_population_direction','0.2426'),
        ('neural_population_direction','r40_carry','-0.4357')]:
        check(score[after]['headline'] - score[before]['headline'] == Decimal(diff), after)
        print(f"{before} -> {after}  {Decimal(diff):+.4f}")
    check(all(score['neural_ot_decode']['metrics'][k] > score['neural_ot']['metrics'][k] for k in METRICS), 'four improvements')
    check(max(score,key=lambda k:score[k]['headline'])=='neural_population_direction', 'P2 high')
    geom=load('analysis/results/decoder_round6/decoder_comparison.json')
    diagnostics=load('analysis/results/decoder_round6/run_manifest.json')['diagnostics']
    check(diagnostics['n_unique_shared_cells']==979,'unique shared cells')
    check(all(diagnostics[key] for key in ['zero_support_bitwise_equal','unshared_cells_bitwise_equal','source_cell_order_fixed']),'decoder controls')
    for which in ('before','after'):
        check(geom[which]['n_shared_rows']==1044,'shared rows')
    check(round(geom['before']['opposite_motion_fraction']*1044)==96 and geom['after']['opposite_motion_fraction']==0, 'direction counts')
    replay=load('replay_comparison.json')
    check(len(replay['scripts'])==4 and len(replay['outputs'])==7,'replay count')
    for n,h in replay['scripts'].items():
        check(digest(n)==h,n)
    check(replay['raw']['panels/T1__val.genes.txt']==digest('panels/T1__val.genes.txt'),'panel')
    for n,r in replay['outputs'].items():
        k=Path(n).name.split('_E10.5')[0]
        check(index[k]['artifact']==n and r['archived_sha256']==r['replayed_sha256']==score[k]['sha256'],n)
        check(r['axes_identical'] and r['shape']==[2000,32285] and r['num_nonidentical']==0,n)
    print('7 recorded local replay hashes match the 7 P2 receipts. Offline check only.')

if __name__=='__main__':
    run()
