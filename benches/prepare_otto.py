"""Stream OTTO JSONL into chronologically ordered click-only complete sessions.

The held-out competition test file is deliberately unused. No event sampling,
item remapping, length truncation or deduplication is applied. SQLite bounds
preparation memory and performs the global session ordering on disk.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
from benchmark_support import sha256


def click_session(record):
    events = [(int(e['ts']), i, int(e['aid'])) for i, e in enumerate(record['events']) if e['type'] == 'clicks']
    if any(ts < 0 or aid < 0 or aid > 2**32 - 1 for ts, _, aid in events):
        raise ValueError('Invalid timestamp or item ID')
    events.sort()  # Stable original event order at equal timestamps.
    return events


def prepare(source, destination, cutoff):
    destination.mkdir(parents=True)
    if shutil.disk_usage(destination).free < source.stat().st_size * 2:
        raise RuntimeError('Require free space of at least twice the JSONL source size')
    dbpath = destination / 'sessions.sqlite'
    db = sqlite3.connect(dbpath)
    db.execute('PRAGMA journal_mode=OFF')
    db.execute('PRAGMA synchronous=OFF')
    db.execute('PRAGMA temp_store=FILE')
    db.execute('CREATE TABLE sessions (split TEXT, last INTEGER, id INTEGER UNIQUE, items TEXT)')
    digest = hashlib.sha256()
    counts = Counter()
    lengths = {'train': Counter(), 'valid': Counter()}
    items = {'train': set(), 'valid': set()}
    timestamps = {'train': [None, None], 'valid': [None, None]}
    batch = []
    start = time.monotonic()
    with source.open('rb') as stream:
        for raw in stream:
            digest.update(raw)
            record = json.loads(raw)
            counts['raw_sessions'] += 1
            counts['raw_events'] += len(record['events'])
            events = click_session(record)
            counts['raw_clicks'] += len(events)
            if len(events) < 2:
                counts['excluded_fewer_than_two_clicks'] += 1
                continue
            first, last = events[0][0], events[-1][0]
            if first < cutoff <= last:
                counts['excluded_boundary_crossing_sessions'] += 1
                counts['excluded_boundary_crossing_clicks'] += len(events)
                continue
            split = 'train' if last < cutoff else 'valid'
            aids = [e[2] for e in events]
            items[split].update(aids)
            lengths[split][len(aids)] += 1
            bounds = timestamps[split]
            bounds[0] = first if bounds[0] is None else min(bounds[0], first)
            bounds[1] = last if bounds[1] is None else max(bounds[1], last)
            batch.append((split, last, int(record['session']), '\t'.join(map(str, aids))))
            if len(batch) == 10000:
                db.executemany('INSERT INTO sessions VALUES (?, ?, ?, ?)', batch)
                db.commit()
                batch.clear()
            if counts['raw_sessions'] % 1000000 == 0:
                print(dict(counts), round(time.monotonic() - start, 1), flush=True)
    db.executemany('INSERT INTO sessions VALUES (?, ?, ?, ?)', batch)
    db.commit()
    metadata = {'source': str(source), 'source_sha256': digest.hexdigest(), 'cutoff_ms': cutoff,
                'cutoff_utc': datetime.fromtimestamp(cutoff / 1000, timezone.utc).isoformat(),
                'counts': dict(counts), 'files': {}, 'preparation_seconds': None,
                'ordering': 'events by (timestamp, original position); sessions by (last click timestamp, original session ID)',
                'task': 'click-only; each prefix targets the complete remaining click suffix, matching existing Illoominate semantics'}
    for split in ('train', 'valid'):
        path = destination / (split + '.tsv')
        with path.open('w', newline='\n') as out:
            for rank, (aids,) in enumerate(db.execute('SELECT items FROM sessions WHERE split=? ORDER BY last, id', (split,))):
                out.write(str(rank) + '\t' + aids + '\n')
        hist = lengths[split]
        metadata['files'][split] = {'sha256': sha256(path), 'sessions': sum(hist.values()),
            'clicks': sum(n * c for n, c in hist.items()), 'distinct_items': len(items[split]),
            'click_timestamp_min_max': timestamps[split], 'length_histogram': dict(sorted(hist.items()))}
    db.close()
    dbpath.unlink()  # Task-owned intermediate database; final prepared files remain.
    metadata['validation_items_unseen_in_train'] = len(items['valid'] - items['train'])
    metadata['preparation_seconds'] = time.monotonic() - start
    (destination / 'manifest.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k: v for k, v in metadata.items() if k != 'files'}, indent=2), flush=True)
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--cutoff', default='2022-08-28T00:00:00+00:00')
    args = parser.parse_args()
    prepare(args.source.resolve(), args.destination.resolve(), int(datetime.fromisoformat(args.cutoff).timestamp() * 1000))
