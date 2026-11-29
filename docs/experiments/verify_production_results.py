"""Verify archived production-sample inputs and reproduce reported comparisons."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data_dir):
    directory = Path(__file__).resolve().parent
    result = json.loads((directory / "additional-convergence-results.json").read_text())
    for split in ("train", "valid", "test"):
        path = data_dir / f"{split}.txt"
        if digest(path) != result["dataset"][split]["sha256"]:
            raise ValueError(f"Input differs from measured production sample: {path}")

    for trial in result["trials"]:
        name = f"{trial['allocation']}-{trial['seed']}/checkpoints.csv"
        path = directory / "trajectories" / name
        if digest(path) != result["output_hashes"][name.replace("/", "\\")]:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for label, field, threshold in [
            ("legacy", "legacy", .1),
            ("aggregate_10", "normalized_aggregate", .1),
            ("aggregate_05", "normalized_aggregate", .05),
        ]:
            eligible = [r for r in rows if int(r["t"]) >= 100 and r[field] and float(r[field]) <= threshold]
            measured = trial["policies"][label]
            stop = int(eligible[0]["t"]) if eligible else 1000
            if stop != measured["t"] or bool(eligible) != measured["passed"]:
                raise ValueError(f"Stopping result mismatch: {name}, {label}")
        by_budget = {int(r["t"]): r for r in rows}
        for budget in trial["budgets"]:
            for field in ("legacy", "normalized_aggregate", "aggregate_mcse", "expected_squared_l2"):
                if budget[field] is None and not by_budget[budget["t"]][field]:
                    continue
                if not math.isclose(float(by_budget[budget["t"]][field]), budget[field], rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError(f"Budget diagnostic mismatch: {name}, {field}")

    analytical = [t for t in result["trials"] if t["allocation"] == "analytical"]
    savings = [1 - t["policies"]["aggregate_10"]["t"] / t["policies"]["legacy"]["t"] for t in analytical]
    print(f"MCSE/.1 permutation savings: {min(savings):.1%} to {max(savings):.1%}")
    for allocation in ("first", "analytical"):
        final = [next(b for b in t["budgets"] if b["t"] == 1000)
                 for t in result["trials"] if t["allocation"] == allocation]
        print(f"{allocation}: Spearman={mean(b['spearman'] for b in final):.6f}, "
              f"bottom-10% overlap={mean(b['bottom_10pct_overlap'] for b in final):.6f}")

    with (directory / "removal/results.csv").open(newline="") as stream:
        removal = list(csv.DictReader(stream))
    for label, selected in [
        ("No removal", [r for r in removal if r["strategy"] == "none"]),
        ("100 permutations, bottom 5%", [r for r in removal
            if r["strategy"].startswith("budget_100_") and r["strategy"].endswith("_0.05")]),
        ("Reference, bottom 5%", [r for r in removal if r["strategy"] == "reference_0.05"]),
    ]:
        print(f"{label}: validation MRR={mean(float(r['valid_mrr']) for r in selected):.6f}, "
              f"test MRR={mean(float(r['test_mrr']) for r in selected):.6f}")
    print("Verified three production input hashes and eight archived checkpoint trajectories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("D:/data"))
    verify(parser.parse_args().data_dir)
