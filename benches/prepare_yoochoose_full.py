"""Prepare all eligible complete sessions from the original Yoochoose clicks ZIP.

Uses a disk-backed session sort. Never extracts over or modifies source data.
The archive must group events by session; a primary key rejects repeated groups.
"""
import argparse
import csv
from contextlib import closing
import io
import itertools
import json
import sqlite3
import zipfile
from pathlib import Path

from prepare_yoochoose import sha256


def prepare(source, destination):
    destination.mkdir(parents=True, exist_ok=False)
    database = destination / "sessions.sqlite"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY, ended TEXT, items TEXT, clicks INTEGER)")
        clicks = eligible = singles = 0
        with zipfile.ZipFile(source) as archive:
            with archive.open("yoochoose-clicks.dat") as raw:
                rows = csv.reader(io.TextIOWrapper(raw, encoding="ascii"))
                for key, group in itertools.groupby(rows, key=lambda row: int(row[0])):
                    events = sorted(group, key=lambda row: row[1])
                    clicks += len(events)
                    # Insert singletons too so duplicate session groups always fail.
                    connection.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                                       (key, events[-1][1], "\t".join(row[2] for row in events), len(events)))
                    eligible += len(events) >= 2
                    singles += len(events) == 1
                    if (eligible + singles) % 100000 == 0:
                        connection.commit()
                        print("sessions", eligible + singles, "clicks", clicks, flush=True)
        connection.commit()
        connection.execute("CREATE INDEX chronological ON sessions(ended, id)")
        cutoff = "2014-09-25T00:00:00.000Z"
        metadata = {"source_sha256": sha256(source), "raw_clicks": clicks,
                    "eligible_sessions": eligible, "excluded_singletons": singles,
                    "cutoff_utc": cutoff, "minimum_session_length": 2,
                    "sampling": "none; all events, repeated items and unseen validation items retained",
                    "recency": "unique rank of (last timestamp, original session ID)", "files": {}}
        for name, predicate in (("train", "ended < ?"), ("valid", "ended >= ?")):
            path = destination / (name + ".tsv")
            count = interactions = 0
            with path.open("w", newline="\n") as stream:
                for rank, (items, length) in enumerate(connection.execute(
                        f"SELECT items, clicks FROM sessions WHERE clicks >= 2 AND {predicate} ORDER BY ended, id", (cutoff,))):
                    stream.write(f"{rank}\t{items}\n")
                    count += 1
                    interactions += length
            metadata["files"][name] = {"sessions": count, "clicks": interactions, "sha256": sha256(path)}
    (destination / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
