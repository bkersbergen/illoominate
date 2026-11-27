"""Run already-built matched binaries serially, alternating revision order.

Pass a directory containing main-time*.exe and feature-time*.exe (or alloc),
and prepared data/train.tsv and data/valid.tsv. Outputs stay in that directory.
"""
import argparse
import csv
import math
import struct
import subprocess
from pathlib import Path


CASES = [(2048, 32, 120, 1), (16384, 32, 120, 1),
         (65536, 32, 120, 1), (262144, 32, 120, 1),
         (65536, 128, 120, 1), (65536, 512, 120, 1),
         (65536, 32, 500, 1), (65536, 32, 120, 2),
         (65536, 32, 120, 4), (65536, 32, 120, 8),
         (262144, 128, 120, 4), (65536, 128, 500, 4)]


def values(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    assert [int(row[0]) for row in rows] == list(range(len(rows)))
    result = [int(row[1], 16) for row in rows]
    assert all(math.isfinite(as_float(bits)) for bits in result)
    return result


def as_float(bits):
    return struct.unpack(">d", bits.to_bytes(8, "big"))[0]


def compare(left, right):
    assert len(left) == len(right) > 0
    # Map finite signed IEEE754 encodings to monotonic integer positions.
    def position(bits):
        return (1 << 63) - (bits & ((1 << 63) - 1)) if bits >> 63 else (1 << 63) + bits

    return (sum(a != b for a, b in zip(left, right)),
            max(abs(as_float(a) - as_float(b)) for a, b in zip(left, right)),
            max(abs(position(a) - position(b)) for a, b in zip(left, right)))


def run(root, mode, repeats):
    assert repeats > 0
    (root / f"equivalence-{mode}.csv").write_text(
        "training,validation,iterations,workers,repeat,unequal,max_absolute_error,max_ulp\n")
    binaries = {}
    for revision in ("main", "feature"):
        matches = list(root.glob(f"{revision}-{mode}*.exe"))
        assert len(matches) == 1, matches
        binaries[revision] = matches[0]
    with (root / f"results-{mode}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["revision", "repeat", "training", "validation", "iterations",
                         "workers", "mode", "load_s", "fit_s", "compute_s", "end_to_end_s",
                         "alloc_calls", "requested_bytes", "peak_extra_live_bytes"])
        for case in CASES:
            for repeat in range(repeats):
                outputs = {}
                order = ("main", "feature") if repeat % 2 == 0 else ("feature", "main")
                for revision in order:
                    bits = root / (revision + "-" + mode + "-" + "-".join(map(str, case)) + f"-{repeat}.bits")
                    result = subprocess.run([str(binaries[revision]), str(root / "data/train.tsv"),
                                             str(root / "data/valid.tsv"), *map(str, case), mode,
                                             str(bits)], capture_output=True, text=True, check=True)
                    row = next(csv.reader([result.stdout.strip()]))
                    writer.writerow([revision, repeat, *row])
                    stream.flush()
                    outputs[revision] = values(bits)
                    print(revision, repeat, result.stdout.strip(), flush=True)
                left, right = outputs["main"], outputs["feature"]
                assert len(left) == len(right) == case[0]
                unequal, error, ulp = compare(left, right)
                with (root / f"equivalence-{mode}.csv").open("a") as comparison:
                    comparison.write(",".join(map(str, [*case, repeat, unequal, error, ulp])) + "\n")
                print("equivalence", case, unequal, error, ulp, flush=True)
    with (root / f"repeatability-{mode}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["training", "validation", "iterations", "workers", "revision",
                         "repeat_pair", "unequal", "max_absolute_error", "max_ulp"])
        for case in CASES:
            for revision in binaries:
                for first in range(repeats):
                    for second in range(first + 1, repeats):
                        prefix = revision + "-" + mode + "-" + "-".join(map(str, case))
                        comparison = compare(values(root / f"{prefix}-{first}.bits"),
                                             values(root / f"{prefix}-{second}.bits"))
                        writer.writerow([*case, revision, f"{first}:{second}", *comparison])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=["time", "alloc"], default="time")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run(args.root, args.mode, args.repeats)
