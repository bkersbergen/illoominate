"""Render archived results without running estimators (requires numpy/matplotlib)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(output=None):
    directory = Path(__file__).resolve().parent
    result = json.loads((directory / "additional-convergence-results.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for allocation, style, label in [
        ("analytical", "-", "Analytical baseline allocation"),
        ("first", "--", "Stochastic baseline allocation"),
    ]:
        trials = [t for t in result["trials"] if t["allocation"] == allocation]
        budgets = [b["t"] for b in trials[0]["budgets"]]
        for ax, field, title in zip(axes.flat,
                ["normalized_aggregate", "normalized_l2", "spearman", "bottom_5pct_overlap"],
                ["Normalized MCSE", "Reference-relative L2 error",
                 "Spearman correlation", "Bottom-5% overlap"]):
            matrix = np.array([[b[field] for b in t["budgets"]] for t in trials])
            line, = ax.plot(budgets, matrix.mean(axis=0), style, marker="o", label=label)
            ax.fill_between(budgets, matrix.min(axis=0), matrix.max(axis=0),
                            alpha=.15, color=line.get_color())
            ax.set(xlabel="Permutations", ylabel=title)
            ax.grid(alpha=.2)
    for threshold in [.1, .05]:
        axes[0, 0].axhline(threshold, color="grey", linestyle=":")
    axes[0, 0].legend(fontsize=9)
    total = result["reference"]["iterations"]
    fig.suptitle("Monte Carlo convergence, VMIS m=100 k=100\n"
                 f"Runs: {min(budgets):,}-{max(budgets):,} permutations (four-seed means and ranges)\n"
                 f"Error and rankings compared against an independent {total:,}-permutation reference")
    fig.tight_layout()
    fig.savefig(output or directory / "additional-convergence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="PNG output path")
    main(parser.parse_args().output)
