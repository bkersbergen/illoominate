"""Bounded whole-session OTTO cohorts for independent workload sensitivity axes."""
from collections import deque
import argparse
import json
from pathlib import Path
from prepare_yoochoose import sha256


def cohorts(source, destination):
    destination.mkdir(parents=True)
    full = deque(maxlen=1048576)
    catalogs = {cap: deque(maxlen=32768) for cap in (262144, 524288)}
    with (source / 'train.tsv').open() as stream:
        for line in stream:
            full.append(line)
            maximum = max(map(int, line.rstrip().split('\t')[1:]))
            for cap, rows in catalogs.items():
                if maximum < cap:
                    rows.append(line)
    assert len(full) == full.maxlen
    groups = {'train': full}
    for cap, rows in catalogs.items():
        assert len(rows) == rows.maxlen, (cap, len(rows))
        groups[f'catalog-{cap}'] = rows
    groups.update({name: [] for name in ('valid', 'length-short', 'length-medium', 'length-long')})
    ranges = {'length-short': (2, 5), 'length-medium': (16, 32), 'length-long': (64, 128)}
    with (source / 'valid.tsv').open() as stream:
        for line in stream:
            if len(groups['valid']) < 2048:
                groups['valid'].append(line)
            length = line.count('\t')
            for name, (low, high) in ranges.items():
                if low <= length <= high and len(groups[name]) < 64:
                    groups[name].append(line)
    metadata = {'source_manifest_sha256': sha256(source / 'manifest.json'), 'files': {},
                'selection': 'latest 1048576 training sessions; latest 32768 complete sessions with all aid < catalog cap; earliest validation sessions in each whole-session length band'}
    for name, rows in groups.items():
        if name.startswith('length-'):
            assert len(rows) == 64
        path = destination / (name + '.tsv')
        with path.open('w', newline='\n') as out:
            out.writelines(rows)
        ids = set()
        lengths = []
        for row in rows:
            aids = list(map(int, row.rstrip().split('\t')[1:]))
            ids.update(aids)
            lengths.append(len(aids))
        metadata['files'][name] = {'sha256': sha256(path), 'sessions': len(rows),
                                  'clicks': sum(lengths), 'distinct_items': len(ids),
                                  'length_min': min(lengths), 'length_max': max(lengths)}
        print(name, metadata['files'][name], flush=True)
    (destination / 'manifest.json').write_text(json.dumps(metadata, indent=2))
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    cohorts(args.source.resolve(), args.destination.resolve())
