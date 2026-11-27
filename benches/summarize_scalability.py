"""Validate raw campaign evidence and export compact, reproducible results."""
import argparse
import csv
import gzip
import json
import math
import statistics
from pathlib import Path

from prepare_yoochoose import sha256
from run_yoochoose import compare, values


def check_outputs(left, right, count):
    a, b = values(left), values(right)
    assert len(a) == len(b) == count, 'Incorrect contribution count'
    result = dict(zip(('unequal', 'max_abs', 'max_ulp'), compare(a, b)))
    assert result['max_abs'] <= 1e-12, result
    return result


def export(source, destination):
    campaign = json.loads((source / 'campaign.json').read_text())
    records = json.loads((source / 'records.json').read_text())
    elapsed = json.loads((source / 'elapsed.json').read_text())
    assert elapsed['campaign_seconds'] <= campaign['budget_seconds']
    root = source.parent
    repository = Path(__file__).resolve().parent.parent
    assert sha256(repository / 'benches/benchmark_scalability.rs') == campaign['build']['scalability_harness_sha256']
    assert sha256(repository / 'src/importance/mc_history.rs') == campaign['build']['history_sha256']
    assert sha256(repository / 'benches/yoochoose-results/Cargo.lock') == campaign['build']['lock_sha256']
    for name, digest in campaign['build']['binaries'].items():
        assert sha256(root / 'builds' / name) == digest
    for split, digest in campaign['data']['hashes'].items():
        assert sha256(root / 'data' / f'{split}.tsv') == digest
        assert digest == campaign['data']['manifest']['files'][split]['sha256']
    indexed = {}
    logs = {}
    for row in records:
        key = (row['case'], row['mode'], row['repeat'], row['revision'])
        assert key not in indexed
        prefix = source / '-'.join(map(str, key))
        assert json.loads(prefix.with_suffix('.json').read_text()) == row
        assert sha256(prefix.with_suffix('.bits')) == row['output_sha256']
        expected = ['load', 'index', 'initialization', 'iteration']
        if row['history_length']:
            expected += ['history_build', 'convergence', 'convergence', 'convergence']
            assert len(row['errors']) == 3 and all(map(math.isfinite, row['errors']))
        else:
            assert not row['errors']
        assert [p['phase'] for p in row['phases']] == expected
        assert all(math.isfinite(p['seconds']) and p['seconds'] >= 0 for p in row['phases'])
        indexed[key] = (row, prefix.with_suffix('.bits'))
        for suffix in ('.stdout', '.stderr'):
            logs[prefix.name + suffix] = prefix.with_suffix(suffix).read_text()
    comparisons = []
    summaries = []
    for case, n, v, h in campaign['cases']:
        for mode, repeat in [('time', 0), ('time', 1), ('alloc', 0)]:
            pair = [indexed[(case, mode, repeat, revision)] for revision in ('main', 'feature')]
            for row, _ in pair:
                assert (row['training'], row['validation'], row['history_length']) == (n, v, h)
            assert pair[0][0]['validation_queries'] == pair[1][0]['validation_queries']
            result = check_outputs(pair[0][1], pair[1][1], n)
            errors = [p[0]['errors'] for p in pair]
            convergence_error = max((abs(a-b) for a, b in zip(*errors)), default=0)
            assert convergence_error <= 1e-12
            comparisons.append(dict(case=case, comparison='between revisions', mode=mode,
                                    repeat=repeat, convergence_max_abs=convergence_error, **result))
        for revision in ('main', 'feature'):
            base = indexed[(case, 'time', 0, revision)]
            nonzero = sum(bits & ((1 << 63) - 1) != 0 for bits in values(base[1]))
            if case.startswith('replay-'):
                assert nonzero > 0, 'Convergence fixture must contain real nonzero contributions'
            for mode, repeat in [('time', 1), ('alloc', 0)]:
                other = indexed[(case, mode, repeat, revision)]
                result = check_outputs(base[1], other[1], n)
                comparisons.append(dict(case=case, comparison=revision + ' repeat/instrumentation',
                                        mode=mode, repeat=repeat, **result))
            timed = [indexed[(case, 'time', i, revision)][0] for i in (0, 1)]
            allocated = indexed[(case, 'alloc', 0, revision)][0]
            for phase in dict.fromkeys(p['phase'] for p in timed[0]['phases']):
                times = [p['seconds'] for row in timed for p in row['phases'] if p['phase'] == phase]
                allocations = [p for p in allocated['phases'] if p['phase'] == phase]
                summaries.append(dict(case=case, revision=revision, training=n, validation=v,
                    validation_queries=timed[0]['validation_queries'], history_length=h, phase=phase,
                    nonzero_contributions=nonzero,
                    samples=len(times), seconds_median=statistics.median(times),
                    seconds_min=min(times), seconds_max=max(times),
                    allocations=max(p['allocations'] for p in allocations),
                    allocated_bytes=max(p['allocated_bytes'] for p in allocations),
                    peak_extra_live_bytes=max(p['peak_extra_live_bytes'] for p in allocations),
                    process_peak_working_set_bytes=max(r['peak_working_set_bytes'] for r in timed),
                    process_peak_commit_bytes=max(r['peak_commit_bytes'] for r in timed)))
    assert len(indexed) == len(campaign['cases']) * 6
    destination.mkdir()
    for name in ('campaign.json', 'records.json', 'elapsed.json', 'hardware.json'):
        (destination / name).write_bytes((source / name).read_bytes())
    (destination / 'comparisons.json').write_text(json.dumps(comparisons, indent=2) + '\n')
    with (destination / 'phases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with gzip.GzipFile(filename=str(destination / 'logs.json.gz'), mode='wb', mtime=0) as stream:
        stream.write(json.dumps(logs, indent=2).encode())
    print(json.dumps(dict(processes=len(records), comparisons=len(comparisons),
        max_absolute_error=max(r['max_abs'] for r in comparisons),
        campaign_seconds=elapsed['campaign_seconds']), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.source, args.destination)
