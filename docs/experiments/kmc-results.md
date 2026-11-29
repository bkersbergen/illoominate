# Monte Carlo convergence and analytical baseline allocation

These three selected experiments use the real production sample in `D:\data`,
not public recommendation datasets. The archived train, validation and test
SHA-256 hashes match the current `train.txt`, `valid.txt` and `test.txt` files.
The sample covers June 2020: 23,753 training sessions (113,601 interactions),
330 validation sessions and 302 test sessions. Input data are not included.

VMIS uses m=100, k=100, MRR@21 and one thread. Four trial seeds are 42, 1042,
2042 and 3042. An independent finite reference combines two 8,000-permutation
streams with seeds 9000000 and 19000000. Their relative L2 disagreement is .0166;
the reference is an estimate, not exact truth. Configuration, dataset profiles,
commands, source/executable hashes and per-seed results are preserved in
[the convergence archive](additional-convergence-results.json).

## 1. Stopping behavior: MAPE versus MCSE

Identical analytical allocation and permutation trajectories isolate the stopping
criterion. Checks start at 100 permutations and repeat every 10. Normalized MCSE
is sqrt(sum of coordinate sample variances / T) divided by the L2 norm of the
running mean. MAPE measures movement of historical running means.

| Criterion / threshold | Stopping permutations | Reference-relative L2 error |
|---|---:|---:|
| MAPE / .1 | 140-160 | .0794-.0861 |
| MCSE / .1 | 110 | .0961-.1008 |
| MCSE / .05 | 430-440 | .0495-.0522 |

MCSE/.1 uses 21-31% fewer permutations than MAPE/.1 on this sample. The equal
numerical thresholds have different meanings and do not imply equal accuracy.
A threshold crossing is not a confidence guarantee or a realized-error bound.
The original [checkpoint trajectories](trajectories/) preserve all diagnostic
values, including failed checks, rather than only the stopping points.

## 2. Allocation: paired fixed-budget comparison

Paired trials reuse the same permutation streams. Stochastic allocation
subtracts baseline b from whichever training observation occurs first;
analytical allocation subtracts b/N from every observation. Uniform permutations
give the same expected correction. This comparison changes allocation, not the
stopping criterion.

At 1,000 permutations, four-seed means are:

| Allocation | Spearman against reference | Bottom-10% overlap |
|---|---:|---:|
| Stochastic | .912935 | .866267 |
| Analytical | .986433 | .985585 |

Aggregate sample variance is about 1.05% lower with analytical allocation.
The archive's paired checks confirm that the mean differences correspond to
integer first-position counts and preserve the total baseline correction.
Most coordinates are tied or have zero observed variance; rank correlation uses
average ranks, and bottom sets resolve ties by stable IDs. This is evidence for
this workload, not a universal variance-reduction result or a resolution of
underlying estimator bias.

![Production-sample convergence and ranking](additional-convergence.png)

Lines show four-seed means and bands show seed ranges, not confidence intervals.
The panels compare allocation at equal budgets. Ranking gains must not be
attributed to the convergence criterion.

## 3. Downstream removal: attribution precision versus utility

[All measured removal strategies](removal/results.csv),
[evaluated rankings](removal/rankings.csv) and
[commands and source/input hashes](removal/provenance.json) are retained.
The experiment compares 100, 150, 250, 500 and 1,000 permutations with the
16,000-permutation reference, keeping random removal and no removal as controls.
Removal fractions are 1%, 5% and 10%.

| Strategy | Validation MRR | Test MRR |
|---|---:|---:|
| No removal | .312237 | .330425 |
| Bottom 5%, 100 permutations (four-seed mean) | .393014 | .321525 |
| Bottom 5%, 16,000-permutation reference | .394218 | .320370 |

A small budget closely matches reference-based removal on this sample.
This is agreement between strategies: test MRR falls relative to no removal.
Selecting data against validation utility can overfit that objective.

## Computational measurements and reproduction

[Production-sample resource measurements](additional-convergence-resources.json)
retain fixed-budget and stopping-method runs with commands, timing, sampled RSS
and hashes. RSS is polled every 50 ms and can miss peaks. Concurrent workloads
confound timing comparisons; these are not controlled speedup measurements.

To verify the input files, checkpoint hashes, stopping times and reported means:

```powershell
python docs/experiments/verify_production_results.py --data-dir D:\data
```

The verifier uses only the Python standard library. To regenerate the four-panel
figure, install NumPy and Matplotlib in your environment, then run:

```powershell
python docs/experiments/plot_kmc_convergence.py
# Optional: --output <another PNG path>
```

The archive contains summaries and diagnostic trajectories, not the large full
attribution vectors or research Rust executables. Source hashes identify the
measured research working state; a recorded Git HEAD alone does not reconstruct
uncommitted sampler changes. Fresh end-to-end sampling requires those historical
sources and matching input data. Plotting and checking the preserved results do
not rerun estimators. Four seeds, one production sample, finite references and
ties limit generalization. No public-dataset experiment is selected here.
