# Structural performance benchmarks

Run Criterion benchmarks in release mode on an otherwise idle machine. Keep the
compiler, dependency resolution, inputs and Rayon worker counts identical between
revisions. Benchmark fixtures are synthetic and require no downloaded datasets.

## Convergence

`benchmark_convergence` measures a single convergence check with 2,048 sessions,
100 or 1,000 contribution samples per session, and one or four Rayon workers.
Fixture construction and pool creation are outside the timed region.

```text
cargo bench --bench benchmark_convergence -- --save-baseline before
cargo bench --bench benchmark_convergence -- --baseline before
```

For the first command, use the implementation before the optimization with the
same benchmark source and manifest entry. Run the second on the optimized code,
sharing Criterion's target directory. Use the default measurement duration for
careful comparisons; the exploratory measurements below used 10 samples, 0.2 s
warmup and 1 s measurement time.

The implementation scans contribution histories in their original summation
order and materializes only the final `min(iterations, 100)` running means.
Scratch storage is `8 * sessions * min(iterations, 100)` bytes plus a vector of
session references, rather than several full history matrices. Input history
storage remains unchanged. This bound is independent of hardware; runtime gains
depend on the workload and machine. Tests compare the original full-matrix
calculation bit-for-bit, including window boundaries, tiny values, NaNs and
infinities, with one and four workers.

Exploratory Windows measurements (Intel Core i9-10900KF, Rust 1.100.0, release mode):

| Workers | Iterations | Original estimate | Bounded estimate |
| --- | --- | --- | --- |
| 1 | 100 | 5.28 ms | 1.29 ms |
| 1 | 1,000 | 49.2 ms | 3.23 ms |
| 4 | 100 | 1.76 ms | 0.611 ms |
| 4 | 1,000 | 32.0 ms | 1.40 ms |

These are local microbenchmark results, not end-to-end speedup claims.

Validation environment limitation: the repository lockfile needs resolution
updates with this installed Cargo, and locked `ethnum 1.5.0` does not compile on
Rust 1.100.0. Tests and both benchmark revisions were therefore built using an
isolated temporary manifest/lockfile, resolving cached dependencies offline and
updating only that temporary lockfile to `ethnum 1.5.3`. The repository manifest
dependencies and lockfile were not changed. Python 3.11's installation directory
was on PATH for the linked Python DLL. Reproduce with the repository's compatible
toolchain, or apply the same isolated dependency resolution to both revisions;
do not compare results built with differing dependencies.

## Leave-one-out neighbor workspace

```text
cargo bench --bench benchmark_loo_workspace -- --save-baseline before
cargo bench --bench benchmark_loo_workspace -- --baseline before
```

Use the same benchmark source on both revisions, as above. This benchmark runs
complete KLoo importance evaluation with VMISKNN, 128 training sessions, 16
validation sessions, eight items per session, a 32-item vocabulary, MRR@21,
`m = 128`, `k = 10` or `50`, and one or four workers. Dataset and model creation
are excluded from timing. Session IDs are dense; items and timestamps are
generated deterministically. HashMap seeds remain randomized as in production.

KLoo now retains one neighbor vector per active validation entry. Clearing and
refilling it preserves neighbor order and scores, while removing an allocation
for each nonempty omitted-neighbor prediction. Capacity grows only when a later
interaction needs more neighbors, and stays bounded by the largest neighborhood
in that entry. It does not reserve the model's configured `k` for empty entries.
Prediction allocations and the parallel contribution reduction are unchanged.
Tests compare utilities bit-for-bit against independently removing and truncating
the full neighbor list, including `k = 0`, empty retrieval, and neighborhoods
smaller than, equal to and larger than `k`.

On the environment above, with the same exploratory Criterion settings:

| Workers | k | Allocating estimate | Workspace estimate |
| --- | --- | --- | --- |
| 1 | 10 | 2.02 ms | 1.95 ms |
| 1 | 50 | 16.5 ms | 16.2 ms |
| 4 | 10 | 0.585 ms | 0.514 ms |
| 4 | 50 | 4.29 ms | 4.19 ms |

The four-worker `k = 10` result was noisy and not statistically significant.
The other local improvements were approximately 2–3%; the allocation reduction
is structural and does not imply the same speedup on other datasets. Full
library tests were run serially because existing configuration tests modify and
assert the process-wide logging level, which can race in parallel test runs.

## Session dataset materialization

```text
cargo bench --bench benchmark_session_dataset -- --save-baseline before
cargo bench --bench benchmark_session_dataset -- --baseline before
```

This benchmark materializes entries (all query prefixes and target suffixes) and
item lists for one session of 8, 64 or 256 items. Construction of the source
dataset is excluded. The same-source, same-dependencies comparison rules above
apply. Returning newly collected vectors directly removes two temporary vector
allocations per interaction and one per item-list call, plus the corresponding
copies. Public return values remain independently owned; the required prefix
and suffix materialization still has quadratic storage in session length.

Local exploratory estimates on the environment above:

| Items | Entry before → after | Item list before → after |
| --- | --- | --- |
| 8 | 1.53 → 0.696 µs | 85.9 → 46.9 ns |
| 64 | 18.0 → 13.6 µs | 96.1 → 55.8 ns |
| 256 | 154 → 95.8 µs | 127 → 79.2 ns |

These isolated materialization gains are not overall evaluation speedups.
Regression tests cover repeated items, prefixes, suffixes, timestamps, missing
and short sessions, existing integer-conversion behavior, and independent owned
outputs.
