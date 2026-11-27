"""Budgeted serial before/after runs; exact commands, raw logs and outputs retained."""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from prepare_yoochoose import sha256
from run_yoochoose_large import measure
from summarize_scalability import check_outputs


def run(builds, matrix, output, budget):
    cases = json.loads(matrix.read_text())
    output.mkdir(parents=True)
    identity = {'cases': cases, 'budget_seconds': budget, 'builds': {}, 'inputs': {},
                'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    for case in cases:
        for label in case['labels']:
            if label not in identity['builds']:
                meta = json.loads((builds / label / 'build.json').read_text())
                for name, digest in meta['binaries'].items():
                    assert sha256(builds / label / name) == digest
                identity['builds'][label] = meta
        for path in case.get('inputs', []):
            if path not in identity['inputs']:
                identity['inputs'][path] = sha256(Path(path))
    (output / 'campaign.json').write_text(json.dumps(identity, indent=2))
    started = time.monotonic()
    records, comparisons = [], []
    for case in cases:
        for mode, repeat in [('time', 0), ('time', 1), ('alloc', 0)]:
            paired = []
            labels = case['labels'] if repeat == 0 else list(reversed(case['labels']))
            for label in labels:
                prefix = output / f"{case['name']}-{mode}-{repeat}-{label}"
                remaining = budget - (time.monotonic() - started)
                if remaining <= 0:
                    raise RuntimeError('Budget exhausted; completed raw records retained')
                command = [str(next((builds / label).glob(mode + '*.exe'))), *case.get('inputs', []),
                           *map(str, case['args']), str(prefix.with_suffix('.bits'))]
                print('START', prefix.name, flush=True)
                record = dict(case=case['name'], label=label, mode=mode, repeat=repeat, command=command)
                try:
                    record.update(measure(command, prefix.with_suffix('.stdout'), prefix.with_suffix('.stderr'), min(120, remaining)))
                except subprocess.TimeoutExpired:
                    (output / 'stopped.json').write_text(json.dumps({'case': case['name'], 'label': label, 'reason': '120s per-child or campaign budget limit', 'elapsed_seconds': time.monotonic() - started}, indent=2))
                    raise
                record['phases'], record['errors'] = [], []
                for line in prefix.with_suffix('.stdout').read_text().splitlines():
                    row = line.split(',')
                    if row[0] == 'phase':
                        record['phases'].append(dict(zip(['phase', 'seconds', 'allocations', 'allocated_bytes', 'peak_extra_live_bytes'], [row[1], float(row[2]), *map(int, row[3:])])) )
                    elif row[0] == 'components':
                        record['update_seconds'], record['check_seconds'] = map(float, row[1:])
                    elif row[0] == 'error':
                        record['errors'].append(float(row[1]))
                    elif row[0] == 'workload':
                        record['workload'] = list(map(int, row[1:]))
                assert all(math.isfinite(p['seconds']) and p['seconds'] >= 0 for p in record['phases'])
                assert all(map(math.isfinite, record['errors']))
                record['output_sha256'] = sha256(prefix.with_suffix('.bits'))
                prefix.with_suffix('.json').write_text(json.dumps(record, indent=2))
                records.append(record)
                paired.append((record, prefix.with_suffix('.bits')))
                (output / 'records.json').write_text(json.dumps(records, indent=2))
                print('DONE', round(record['process_wall_s'], 2), flush=True)
            result = check_outputs(paired[0][1], paired[1][1], case['args'][0])
            convergence = max((abs(a - b) for a, b in zip(paired[0][0]['errors'], paired[1][0]['errors'])), default=0)
            assert convergence <= 1e-12
            comparisons.append(dict(case=case['name'], mode=mode, repeat=repeat, convergence_max_abs=convergence, **result))
            (output / 'comparisons.json').write_text(json.dumps(comparisons, indent=2))
    (output / 'elapsed.json').write_text(json.dumps({'campaign_seconds': time.monotonic() - started}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('builds', 'matrix', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--budget', type=int, default=1500)
    args = parser.parse_args()
    run(args.builds.resolve(), args.matrix.resolve(), args.output.resolve(), args.budget)
