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

## Bounded Monte Carlo history

```text
cargo bench --bench benchmark_mc_history
```

This benchmark compares retained contribution vectors against the private
bounded history implementation in the same executable. Both receive identical
precomputed contributions for 256 sessions and 100 or 1,000 iterations, check
convergence every ten iterations starting at 100, and produce final session
means. Fixture construction and Rayon pool creation are excluded; history
allocation, updates, checks and final output construction are included. The
retained version uses the optimized public convergence function from the first
change. This isolates history management, excluding model evaluation and
permutation generation.

Each session now retains at most 100 running means in a ring, two sequential
totals, and an iteration count. The two totals preserve the original floating
point identities: convergence accumulates from positive zero, while final
importance uses the negative-zero identity of `Iterator::sum`. Contributions,
permutations, prediction logic, parallel reductions and convergence-check
scheduling are unchanged. Errors and final importance values are compared
bit-for-bit with retained samples over 1,003 iterations and one/four workers,
including ring wraparound, signed zeros, tiny values, cancellation, NaNs and
infinities. Tests use the same HashMap hasher and traversal order; this preserves
existing arithmetic rather than introducing a new cross-run determinism claim.

For `N` sessions and `T` iterations, history payload is bounded by `800 * N`
bytes instead of `8 * N * T` bytes, excluding collection overhead and spare
capacity. The ring reserves all 100 slots on a session's first contribution;
runs shorter than 100 iterations can therefore reserve more history space than
before. Each convergence check uses only a vector of session references rather
than another matrix of trailing means, and performs no prefix rescan. Updating
the history still processes every contribution. These bounds are structural;
they do not imply a fixed end-to-end runtime improvement.

Local estimates with the environment and exploratory settings above:

| Workers | Iterations | Retained history | Bounded history |
| --- | --- | --- | --- |
| 1 | 100 | 0.539 ms | 0.413 ms |
| 1 | 1,000 | 19.0 ms | 10.2 ms |
| 4 | 100 | 0.455 ms | 0.381 ms |
| 4 | 1,000 | 9.75 ms | 6.16 ms |

The one-worker measurements had outliers. These short synthetic runs demonstrate
local history-management timings; representative dataset measurements remain
necessary for end-to-end performance claims.

## Complete KMC-Shapley computation

`benchmark_kmc_end_to_end` times `compute_importance`, including random-score
evaluation, seeded permutations, retrieval, incremental prediction, parallel
contribution reduction, history updates and convergence checks. Model fitting,
fixture construction and Rayon pool creation are outside the timed region.
Synthetic sessions have eight items from a vocabulary of 128; VMIS uses
`m = training sessions`, `k = 20`, and MRR@21. Sorted dataset keys ensure that
each revision receives identical seeded permutations and reduction inputs.
The zero convergence threshold forces all requested iterations; checks still
run every ten iterations after iteration 100. Seed is 42.

```text
cargo bench --bench benchmark_kmc_end_to_end -- --save-baseline before
cargo bench --bench benchmark_kmc_end_to_end -- --baseline before
```

Share `CRITERION_HOME` when manifests or worktrees differ, as Criterion otherwise
may store baselines under different manifest directories. Use identical fixture
source and dependency resolution for both revisions.

Prediction storage is now reused within each validation entry. VMIS selects and
sorts in that buffer before replacing scores with the same unit scores as before.
The default trait method preserves compatibility with other model implementations.
No contribution arithmetic or reduction grouping changes. Full-computation tests
compare bit-for-bit against an allocating full-sort prediction oracle with one
and four workers, including fixed-length and convergence-stopped runs.

Local exploratory estimates, using the compiler/dependencies and short Criterion
settings described above, compare `1e6418b` against prediction-buffer reuse:

| Training / validation | Iterations | Workers | Before | Reused predictions |
| --- | --- | --- | --- | --- |
| 128 / 16 | 120 | 1 | 193 ms | 161 ms |
| 128 / 16 | 120 | 4 | 58.8 ms | 44.3 ms |
| 512 / 64 | 120 | 1 | 1.89 s | 1.50 s |
| 512 / 64 | 120 | 4 | 529 ms | 438 ms |
| 128 / 16 | 1,000 | 1 | 1.18 s | 892 ms |
| 128 / 16 | 1,000 | 4 | 335 ms | 256 ms |

Criterion reported improvements in all six cases. Some measurements had outliers;
these are synthetic local results, not production dataset or multi-machine claims.
Structurally, prediction storage grows only when a larger candidate set is seen,
instead of being allocated for every accepted neighbor.

Retrieval storage is also retained within each validation entry: the deduplication
set, recency heap, similarity map, ranking buffer and neighbor output are cleared
between queries while retaining capacity. Storage remains local to parallel tasks;
there is no shared cache or lock. Similarities and ranking insertion order are
unchanged. Explicit retrieval expectations cover repeated items, positional decay,
recency cutoffs, ties, empty queries and successive unrelated queries.

An additional run against prediction reuse alone measured 152 ms / 42.5 ms
(128/16, 120 iterations, one/four workers), 1.45 s / 399 ms (512/64, 120),
and 848 ms / 261 ms (128/16, 1,000). Criterion detected improvements in the
first five cases; the last case had outliers and no significant change.
These are additional full-computation measurements, not isolated retrieval timings.

The candidate heap and VMIS preaggregate are retained across interactions as well.
Clearing them preserves each query's independent initial state; the generic model
fallback recreates its initial preaggregate, including any model-specific initial
contents. The full-computation oracle test exercises this allocating fallback
against VMIS reuse. The preaggregate still reserves its existing 1,000-item capacity,
but once per validation entry rather than once per interaction.

Compared with retrieval reuse alone, the next full-computation run measured
146 ms / 38.9 ms (128/16, 120 iterations), 1.42 s / 395 ms (512/64, 120),
and 763 ms / 214 ms (128/16, 1,000), with one/four workers respectively.
Criterion detected improvements in five cases; 512/64 with four workers showed
no significant change. No contribution arithmetic or parallel grouping changed.

### Cumulative validation against main

The complete computation benchmark was also run against `main` at `2def10f`,
using the same benchmark source, sorted fixture keys, temporary dependency lock,
compiler and settings above. The optimized revision includes all seven structural
changes through `9af6ba4`, including bounded convergence/history storage. These
measurements include initialization of each computation, not model fitting.

| Training / validation | Iterations | Workers | Main | Optimized | Estimate reduction |
| --- | --- | --- | --- | --- | --- |
| 128 / 16 | 120 | 1 | 196 ms | 155 ms | 21% |
| 128 / 16 | 120 | 4 | 55.1 ms | 39.1 ms | 29% |
| 512 / 64 | 120 | 1 | 1.94 s | 1.41 s | 27% |
| 512 / 64 | 120 | 4 | 591 ms | 396 ms | 33% |
| 128 / 16 | 1,000 | 1 | 1.30 s | 767 ms | 41% |
| 128 / 16 | 1,000 | 4 | 417 ms | 213 ms | 49% |

Criterion reported improvement in every case (`p < 0.05`); some runs had outliers.
This establishes cumulative gains for these complete synthetic computations,
without establishing production-dataset performance or universal speedup factors.

A separate instrumented run compared all final session values with the original
implementation, using these three fixtures plus a convergence-stopped 128/16 run
(threshold `f64::MAX`, stopping at iteration 100). All 1,792 values matched
bit-for-bit across one and four workers. This is observed equivalence for the
fixtures, not a guarantee that arbitrary Rayon schedules or unordered production
dataset keys produce bitwise identical results between separate executions.

The same temporary harness wrapped the system allocator to count allocations
and reallocations during `compute_importance`, after fixture/model/pool setup.
The table shows one-worker observations. Requested bytes count each allocation
or reallocation's full requested size; peak is live requested heap bytes above
the pre-computation level, excluding allocator metadata and fragmentation. These
are heap instrumentation results, not process RSS or Criterion timings.

| Training / validation / iterations | Allocation calls, main → optimized | Requested bytes, main → optimized | Peak extra live bytes, main → optimized |
| --- | --- | --- | --- |
| 128 / 16 / 120 | 811,335 → 187,538 | 804,485,033 → 240,687,829 | 522,632 → 170,110 |
| 512 / 64 / 120 | 7,233,863 → 746,689 | 6,147,628,437 → 2,277,041,813 | 2,072,456 → 569,662 |
| 128 / 16 / 1,000 | 6,203,898 → 714,746 | 6,040,887,289 → 953,598,181 | 4,185,736 → 170,110 |

Four-worker peak extra live bytes were 534,032 → 331,449,
2,074,640 → 899,005 and 4,193,336 → 325,150 respectively; task scheduling affects
overlap and therefore peak storage. Early-stopped runs also reduced allocations
and peak usage. Reusable retrieval storage retains both its similarity map and
ranking vector until the entry finishes, and reserves capacity from `m`; this
can increase local storage for sparse queries. Whole-computation heap reductions
here do not imply that each individual workspace uses less peak memory.

### Reusable permutation storage and corpus scaling

KMC now collects the training keys once per complete computation and retains the
permutation and inverse-index buffers between iterations. Each shuffle starts
from the original key order and uses the original seed; the inverse index is
fully overwritten. This removes four corpus-sized allocations per iteration,
replacing them with three initial allocations. On a 64-bit target the buffers
occupy `16 * training` bytes; retaining the original keys adds `4 * training`
bytes while an iteration runs. Copying and shuffling the keys and populating the
inverse index still take O(training) time. There is no unsafe uninitialized
storage, shared mutable state or change to contribution arithmetic.

The end-to-end fixture now prepares its ordered keys during setup instead of
sorting them on each `collect_keys` call. Both revisions in the following fresh
comparison use that fixture; do not compare these timings directly with earlier
tables. Two additional cases use 8,192 / 32,768 training sessions, 64 validation
sessions, 120 iterations, vocabulary 4,096 and retrieval cap `m = 64` (`k = 20`).
They expose corpus-scaled overhead while keeping retrieval bounded.

Compared with `e8a62e6`, full-computation estimates with one/four workers were:

| Training / validation / iterations | Before | Reused permutation storage |
| --- | --- | --- |
| 128 / 16 / 120 | 154 / 38.9 ms | 150 / 39.1 ms |
| 512 / 64 / 120 | 1,424 / 399 ms | 1,416 / 391 ms |
| 128 / 16 / 1,000 | 781 / 217 ms | 769 / 232 ms |
| 8,192 / 64 / 120 | 1,015 / 314 ms | 1,007 / 305 ms |
| 32,768 / 64 / 120 | 2,115 / 797 ms | 2,113 / 793 ms |

Only the 8,192-session four-worker case showed a significant improvement (about
3%, `p = 0.01`); the other cases were within noise, including an outlier in the
1,000-iteration four-worker run. This change primarily reduces allocation traffic.
Instrumented one-worker runs removed 477 allocation calls at 120 iterations and
3,997 at 1,000. At 32,768 sessions, requested allocation bytes fell from
2,893,877,427 to 2,815,758,515; peak extra live bytes rose from 31,172,542 to
31,588,514. Peak measurements also include unrelated scratch overlap and hash
table allocation variation. The buffer storage bound above is deterministic.

An independent before/after harness checked all 83,712 final values from the five
benchmark fixtures plus the convergence-stopped fixture, with one/four workers:
all matched bit-for-bit. A regression test also checks nonconsecutive/repeated
iterations and inverse indices against independently generated permutations.
These measurements use the compiler, dependency workaround and short Criterion
settings described above.

### Random-score input reuse

Random-score initialization now borrows each shuffled session from its existing
item buffer, grows the query one item at a time, and reuses query/target vectors
across sessions within each parallel trial. This removes session copies and
repeated prefix construction without changing shuffle order, retrieval, prediction
or metric calls. Query construction changes from O(length?) to O(length) per
session; target construction remains O(length?) under the existing metric API.
Scratch capacity is bounded by the longest session in a trial. No new public API,
cache policy or shared state is required.

Against `27a2407`, instrumented one-worker full computations removed 23,700
allocation calls and 1,454,400 requested bytes with 16 validation sessions, or
95,700 calls and 5,908,800 bytes with 64 validation sessions. These savings occur
once per Shapley computation, independently of its Monte Carlo iteration count;
peak extra live bytes in these fixtures were unchanged. They are structural
allocation reductions, not a claim of equivalent runtime gains.

A regression test compares the mean and standard deviation against bit patterns
captured from the previous implementation, using repeated items and unequal,
empty and singleton sessions with one/four workers. The independent full-computation
comparison again matched all 83,712 final values bit-for-bit.

Full-computation Criterion estimates before/after this change (one/four workers)
were 144.56/38.603 ? 144.02/38.480 ms (128/16/120),
1,403.1/393.83 ? 1,407.8/394.28 ms (512/64/120),
769.08/210.08 ? 761.26/223.67 ms (128/16/1,000),
1,001.2/296.75 ? 1,002.3/291.91 ms (8,192/64/120), and
2,069.3/790.67 ? 2,112.9/755.03 ms (32,768/64/120).
Only the 8,192-session four-worker case showed a significant improvement
(1.6%, `p < 0.05`); the other comparisons were within noise. The short measurement
window and outliers limit conclusions about small runtime differences.

### Fresh cumulative full-computation comparison

The following fresh main (`2def10f`) versus final feature comparison uses the
current fixture with precomputed ordered keys on both revisions. It includes
random-score initialization, all Monte Carlo iterations, contribution reduction,
history and convergence checks. Setup/model fitting remain outside timing.
The compiler, temporary dependency workaround and Criterion settings are the same
as described above. These are local point estimates, not hardware-independent
speedup guarantees; the final run was statistically compared against `27a2407`
as reported above, rather than against main.

| Training / validation / iterations | Main, one/four workers | Final feature, one/four workers |
| --- | --- | --- |
| 128 / 16 / 120 | 199.14 / 54.802 ms | 144.02 / 38.480 ms |
| 512 / 64 / 120 | 1,951.6 / 554.86 ms | 1,407.8 / 394.28 ms |
| 128 / 16 / 1,000 | 1,260.2 / 412.60 ms | 761.26 / 223.67 ms |
| 8,192 / 64 / 120 | 1,435.2 / 461.81 ms | 1,002.3 / 291.91 ms |
| 32,768 / 64 / 120 | 2,920.9 / 1,026.0 ms | 2,112.9 / 755.03 ms |

An independent main/final comparison matched all 83,712 final Shapley values
bit-for-bit across these fixtures and early stopping with one/four workers.

Estimated cumulative runtime reductions range from 26% to 46% across these ten
cases. This validates complete Shapley computations rather than extrapolating
microbenchmark improvements. Longer measurement windows, longer sessions and
representative real datasets remain needed for broader claims.

### Remaining opportunities and numerical constraints

The parallel contribution reduction still uses the original Rayon reduction tree
and elementwise additions. A release-mode allocator probe of its existing
`left.into_iter().zip(right).map(...).collect()` expression with this compiler
confirmed reuse of the left vector and zero additional allocations for lengths
0, 1, 128, 512 and 1,000,000. Rewriting that expression alone would not remove an
allocation in this environment.

Each validation entry still creates and zeroes a dense training-sized contribution
vector. This requires O(training × validation) initialization per iteration and
training-sized buffers for concurrent tasks. Accumulating several entries into
one worker buffer could reduce this traffic, but changes floating-point addition
grouping and may affect convergence near a threshold. It needs a separately
justified numerical contract and representative measurements before adoption.

A temporary sparse `HashMap<session, contribution>` prototype retained per-entry
updates and the reduction's left/right grouping, materializing a dense result
only at the end. Against `e8a62e6` with the current fixture, 128/16/120 measured
157 / 41.9 ms (one/four workers), and 32,768/64/120 measured 2,153 / 679 ms.
The large four-worker case improved about 15%, but the small four-worker case
regressed about 8%; neither one-worker case improved significantly. It was not
adopted. Hashing and larger per-element storage penalize dense workloads, while
an adaptive dense/sparse representation would add conversion policy and multiple
reduction cases. The evidence does not yet justify that added complexity or a
changed floating-point grouping. These are exploratory timings of a rejected
prototype, not correctness validation or shipped performance gains.

Other candidates are materializing validation prefixes/targets on every iteration,
recreating entry workspaces between iterations, allocating metric objects for each
interaction, and the initial random-score evaluation's repeated retrievals.
Caching all materialized entries would trade allocation traffic for dataset-sized
retained memory; a borrowed sequence interface or bounded worker-local storage
needs evaluation first. Validation key collection and progress formatting also
remain, with lower expected impact. The current benchmark covers four corpus
sizes, two worker counts, bounded retrieval and longer histories; longer sessions
and representative real datasets remain necessary before
choosing the next optimization or making broader scalability claims.
