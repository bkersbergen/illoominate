"""Independently validate complete campaign outputs and export compact evidence."""
import argparse
import csv
import gzip
import json
import math
import statistics
from pathlib import Path
from prepare_yoochoose import sha256
from summarize_scalability import check_outputs


def export(source, destination):
    campaign = json.loads((source / 'campaign.json').read_text())
    elapsed = json.loads((source / 'elapsed.json').read_text())
    assert elapsed['campaign_seconds'] <= campaign['budget_seconds']
    records = json.loads((source / 'records.json').read_text())
    indexed, logs = {}, {}
    for row in records:
        key = (row['case'], row['mode'], row['repeat'], row['label'])
        assert key not in indexed
        prefix = source / '-'.join(map(str, key))
        assert json.loads(prefix.with_suffix('.json').read_text()) == row
        assert sha256(prefix.with_suffix('.bits')) == row['output_sha256']
        expected = ['combined'] if 'update_seconds' in row else ['load', 'index', 'initialization', 'iteration']
        if [p['phase'] for p in row['phases']] == ['history', 'convergence']:
            expected = ['history', 'convergence']
        if any(p['phase'] == 'preparation' for p in row['phases']):
            expected.insert(1, 'preparation')
        assert [p['phase'] for p in row['phases']] == expected
        assert len(row['errors']) == (1 if expected in (['combined'], ['history', 'convergence']) else 0)
        assert all(map(math.isfinite, row['errors']))
        assert all(math.isfinite(p['seconds']) and p['seconds'] >= 0 for p in row['phases'])
        indexed[key] = (row, prefix.with_suffix('.bits'))
        for suffix in ('.stdout', '.stderr'):
            logs[prefix.name + suffix] = prefix.with_suffix(suffix).read_text()
    comparisons, summaries = [], []
    for case in campaign['cases']:
        name, labels, n = case['name'], case['labels'], case['args'][0]
        for mode, repeat in [('time', 0), ('time', 1), ('alloc', 0)]:
            pair = [indexed[(name, mode, repeat, label)] for label in labels]
            assert pair[0][0].get('workload') == pair[1][0].get('workload')
            difference = max((abs(a-b) for a,b in zip(pair[0][0]['errors'], pair[1][0]['errors'])), default=0)
            assert difference <= 1e-12
            comparisons.append(dict(case=name, comparison='between revisions', mode=mode, repeat=repeat,
                                    convergence_max_abs=difference, **check_outputs(pair[0][1], pair[1][1], n)))
        for label in labels:
            base = indexed[(name, 'time', 0, label)]
            for mode, repeat in [('time', 1), ('alloc', 0)]:
                other = indexed[(name, mode, repeat, label)]
                assert base[0].get('workload') == other[0].get('workload')
                difference = max((abs(a-b) for a,b in zip(base[0]['errors'], other[0]['errors'])), default=0)
                assert difference <= 1e-12
                comparisons.append(dict(case=name, comparison=label+' repeat/instrumentation', mode=mode,
                                        repeat=repeat, convergence_max_abs=difference,
                                        **check_outputs(base[1], other[1], n)))
            timed = [indexed[(name, 'time', r, label)][0] for r in (0, 1)]
            allocated = indexed[(name, 'alloc', 0, label)][0]
            for p in allocated['phases']:
                times = [next(q['seconds'] for q in row['phases'] if q['phase'] == p['phase']) for row in timed]
                result = dict(case=name, label=label, phase=p['phase'], seconds_median=statistics.median(times),
                              seconds_min=min(times), seconds_max=max(times), allocations=p['allocations'],
                              allocated_bytes=p['allocated_bytes'], peak_extra_live_bytes=p['peak_extra_live_bytes'],
                              process_peak_working_set_bytes=max(row['peak_working_set_bytes'] for row in timed),
                              process_peak_commit_bytes=max(row['peak_commit_bytes'] for row in timed))
                for component in ('update_seconds', 'check_seconds'):
                    if component in timed[0]:
                        result[component] = statistics.median(row[component] for row in timed)
                summaries.append(result)
    assert len(indexed) == len(campaign['cases']) * 6
    destination.mkdir(parents=True)
    for name in ('campaign.json', 'records.json', 'elapsed.json'):
        (destination / name).write_bytes((source / name).read_bytes())
    (destination / 'comparisons.json').write_text(json.dumps(comparisons, indent=2)+'\n')
    with (destination / 'phases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with gzip.GzipFile(filename=str(destination / 'raw-logs.json.gz'), mode='wb', mtime=0) as stream:
        stream.write(json.dumps(logs, sort_keys=True).encode())
    print('Validated', len(records), 'runs and', len(comparisons), 'full-vector comparisons')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.source.resolve(), args.destination.resolve())
