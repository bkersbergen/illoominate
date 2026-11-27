"""Prepare nested, complete-session Yoochoose workloads; never modify the input.

Input: quarter-sample TSV with session_id, item_id, timestamp columns.
Output is deliberately outside the repository by default (explicit destination).
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source, destination):
    assert source.resolve() not in [(destination / name).resolve()
                                    for name in ("train.tsv", "valid.tsv", "manifest.json")]
    assert not any((destination / name).exists()
                   for name in ("train.tsv", "valid.tsv", "manifest.json")), destination
    destination.mkdir(parents=True, exist_ok=True)
    sessions = {}
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            sessions.setdefault(int(row["session_id"]), []).append(
                (int(row["timestamp"]), int(row["item_id"]))
            )
    # Stable sort retains source event order for equal timestamps. Keep repeats.
    ordered = []
    for key, events in sessions.items():
        events.sort(key=lambda event: event[0])
        if len(events) >= 2:
            ordered.append((events[-1][0], key, [item for _, item in events]))
    ordered.sort(key=lambda session: session[:2])
    # UTC 2014-09-25: fixed chronological holdout, no training leakage.
    cutoff = 1411603200
    metadata = {"source_sha256": sha256(source),
                "cutoff_unix": cutoff, "minimum_session_length": 2,
                "recency": "unique rank of (last timestamp, original session ID)",
                "files": {}}
    for name, rows in (("train", [row for row in ordered if row[0] < cutoff][-262144:]),
                       ("valid", [row for row in ordered if row[0] >= cutoff][:512])):
        path = destination / (name + ".tsv")
        with path.open("w", newline="\n") as stream:
            for rank, (_, _, items) in enumerate(rows):
                stream.write("\t".join(map(str, [rank, *items])) + "\n")
        metadata["files"][name] = {"sessions": len(rows),
                                    "clicks": sum(len(row[2]) for row in rows),
                                    "sha256": sha256(path)}
    (destination / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    prepare(arguments.source, arguments.destination)
