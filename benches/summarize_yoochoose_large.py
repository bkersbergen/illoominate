"""Export a completed campaign's compact, auditable evidence and median tables.

Large attribution files remain in the campaign directory; their SHA256 digests
are retained. Partial exports explicitly retain coverage of the original matrix.
"""
import argparse
import csv
import gzip
import json
import statistics
from pathlib import Path

from prepare_yoochoose import sha256
from run_yoochoose import values, compare


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(source, destination, repeats, completed_only=False):
    campaign = json.loads((source / "campaign.json").read_text())
    coverage, selected, incomplete_logs = [], [], {}
    for case in campaign["matrix"]:
        required, record_paths = [], []
        for mode in ("time", "alloc"):
            for repeat in range(repeats if mode == "time" else 1):
                prefix = f"{case['name']}-{mode}-{repeat}"
                required.append(source / f"{prefix}-equivalence.json")
                for revision in ("main", "feature"):
                    stem = f"{prefix}-{revision}"
                    record_paths.append(source / f"{stem}.json")
                    required.extend(source / f"{stem}.{suffix}" for suffix in ("json", "bits", "stdout", "stderr"))
        missing = [path.name for path in required if not path.exists()]
        coverage.append(dict(case=case["name"], status="incomplete" if missing else "complete",
                             completed_runs=sum(path.exists() for path in record_paths),
                             expected_runs=len(record_paths), missing_files=";".join(missing)))
        if missing and not completed_only:
            raise FileNotFoundError(source / missing[0])
        if not missing:
            selected.append(case)
        else:
            for path in required:
                if path.suffix in (".stdout", ".stderr") and path.exists():
                    incomplete_logs[path.name] = path.read_text()
    assert selected, "No complete workloads to export"
    records, equivalence, repeatability, summaries = [], [], [], []
    logs = {}
    tables = ["| Workload | Main seconds | Feature seconds | Runtime reduction | Main peak GiB | Feature peak GiB |",
              "|---|---:|---:|---:|---:|---:|"]
    allocation_tables = ["| Workload | Main allocation calls | Feature allocation calls | Reduction | Main peak extra GiB | Feature peak extra GiB |",
                         "|---|---:|---:|---:|---:|---:|"]
    for case in selected:
        name = case["name"]
        timings = {revision: [] for revision in ("main", "feature")}
        allocations = {}
        for mode in ("time", "alloc"):
            for repeat in range(repeats if mode == "time" else 1):
                prefix = f"{name}-{mode}-{repeat}"
                pair = json.loads((source / f"{prefix}-equivalence.json").read_text())
                assert pair["passed"]
                if case["threshold"] > 0:
                    assert pair["both_converged"], "Capped runs cannot stand in for convergence"
                equivalence.append({"case": name, "mode": mode, "repeat": repeat, **pair})
                for revision in timings:
                    stem = f"{prefix}-{revision}"
                    record = json.loads((source / f"{stem}.json").read_text())
                    assert record["case"] == case
                    assert (record["revision"], record["mode"], record["repeat"]) == (revision, mode, repeat)
                    assert record["actual_iterations"] == pair["actual_iterations"]
                    if case["threshold"] == 0:
                        assert record["actual_iterations"] == case["iterations"]
                    else:
                        assert record["final_mc_error"] < case["threshold"]
                    assert sha256(source / f"{stem}.bits") == record["output_sha256"]
                    records.append(record)
                    if mode == "time":
                        timings[revision].append(record)
                    else:
                        allocations[revision] = record
                    for suffix in ("stdout", "stderr"):
                        filename = f"{stem}.{suffix}"
                        logs[filename] = (source / filename).read_text()
                a, b = [values(source / f"{prefix}-{revision}.bits") for revision in timings]
                assert len(a) == len(b) == case["training"]
                comparison = compare(a, b)
                assert comparison[1] <= 1e-12, "Paired attribution tolerance exceeded"
                assert comparison[1] == pair["max_absolute_error"]
            for revision in timings:
                reference = values(source / f"{name}-{mode}-0-{revision}.bits")
                assert len(reference) == case["training"]
                candidates = [(mode, repeat) for repeat in range(1, repeats)] if mode == "time" else [("time", 0)]
                for other_mode, repeat in candidates:
                    comparison = compare(reference, values(source / f"{name}-{other_mode}-{repeat}-{revision}.bits"))
                    assert comparison[1] <= 1e-12
                    repeatability.append(dict(case=name, revision=revision, reference=f"{mode}-0",
                                              candidate=f"{other_mode}-{repeat}", unequal=comparison[0],
                                              max_absolute_error=comparison[1], max_ulp=comparison[2]))
        medians = {revision: statistics.median(r["end_to_end_s"] for r in rows) for revision, rows in timings.items()}
        peaks = {revision: max(r["peak_working_set_bytes"] for r in rows) / 2**30 for revision, rows in timings.items()}
        tables.append(f"| {name} | {medians['main']:.1f} | {medians['feature']:.1f} | "
                      f"{100 * (1 - medians['feature'] / medians['main']):.1f}% | {peaks['main']:.2f} | {peaks['feature']:.2f} |")
        summary = dict(case=name, runtime_reduction=1 - medians['feature'] / medians['main'])
        for revision, rows in timings.items():
            for label, aggregate in (("min", min), ("median", statistics.median), ("max", max)):
                for field in ("end_to_end_s", "compute_s", "process_wall_s"):
                    summary[f"{revision}_{label}_{field}"] = aggregate(row[field] for row in rows)
            for field in ("peak_working_set_bytes", "peak_commit_bytes", "actual_iterations"):
                summary[f"{revision}_max_{field}"] = max(row[field] for row in rows)
            for field in ("alloc_calls", "requested_bytes", "peak_extra_live_bytes"):
                summary[f"{revision}_{field}"] = allocations[revision][field]
        summaries.append(summary)
        allocation_tables.append(f"| {name} | {allocations['main']['alloc_calls']:,} | "
                                 f"{allocations['feature']['alloc_calls']:,} | "
                                 f"{100 * (1 - allocations['feature']['alloc_calls'] / allocations['main']['alloc_calls']):.1f}% | "
                                 f"{allocations['main']['peak_extra_live_bytes'] / 2**30:.2f} | "
                                 f"{allocations['feature']['peak_extra_live_bytes'] / 2**30:.2f} |")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "campaign.json").write_text(json.dumps(campaign, indent=2) + "\n")
    (destination / "export.json").write_text(json.dumps(dict(
        complete=len(selected) == len(campaign["matrix"]), timing_repeats=repeats,
        selection="all complete workloads" if completed_only else "entire matrix",
        included_cases=[case["name"] for case in selected]), indent=2) + "\n")
    write_csv(destination / "coverage.csv", coverage)
    (destination / "records.json").write_text(json.dumps(records, indent=2) + "\n")
    # gzip has a fixed timestamp so a repeated export has identical bytes.
    (destination / "logs.json.gz").write_bytes(gzip.compress(json.dumps(logs, sort_keys=True).encode(), mtime=0))
    (destination / "incomplete-logs.json.gz").write_bytes(gzip.compress(json.dumps(incomplete_logs, sort_keys=True).encode(), mtime=0))
    scalar_records = [{**{k: v for k, v in r.items() if k not in ("case", "command")},
                       **r["case"]} for r in records]
    write_csv(destination / "results.csv", scalar_records)
    write_csv(destination / "summary.csv", summaries)
    write_csv(destination / "equivalence.csv", equivalence)
    write_csv(destination / "repeatability.csv", repeatability)
    (destination / "table.md").write_text("\n".join(tables) + "\n")
    (destination / "allocation-table.md").write_text("\n".join(allocation_tables) + "\n")
    print("\n".join(tables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--completed-only", action="store_true",
                        help="Export all fully measured workloads and explicitly mark missing matrix coverage")
    args = parser.parse_args()
    assert args.repeats > 0
    summarize(args.source, args.destination, args.repeats, args.completed_only)
