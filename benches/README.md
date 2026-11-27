# Structural performance benchmarks

The [final cumulative campaign](cumulative-results/README.md) compares committed
`main` directly with the complete performance feature through `2b93123`. It reuses
temporal OTTO cohorts up to 1,048,576 training sessions, separates preparation,
index, initialization, one iteration, history updates and convergence checks,
and records timings, allocations, requested bytes and peak memory. This is the
current cumulative evidence; the reports below retain their original baselines.

Run Criterion benchmarks in release mode on an otherwise idle machine. Keep the
compiler, dependency resolution, inputs and Rayon worker counts identical between
revisions. The microbenchmarks use synthetic fixtures; the
[Yoochoose validation](#yoochoose-real-workload-validation) below uses real sessions.
The later [large-workload campaign](yoochoose-large-results/README.md) uses
full-archive preparation and reports completed 262k/1m-training comparisons,
including process peak memory. It was stopped for runtime budget after two
workloads; the remaining declared cases and convergence evidence are incomplete.
The short workloads below are complementary evidence, not full-scale validation.

The [bounded scalability campaign](scalability-results/README.md) separates index
construction, initialization, one Monte Carlo iteration and convergence checks.
It covers up to 2,375,300 training sessions and 32,768 validation sessions using
the supplied replicated session dataset, with explicit limits on interpretation.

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
microbenchmark improvements. The Yoochoose section below extends this evidence
to real sessions; broader datasets and longer measurement windows are still
needed for general speedup claims.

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
remain, with lower expected impact. These synthetic benchmarks cover four corpus
sizes, two worker counts, bounded retrieval and longer histories. The real-session
measurements below determine which remaining costs warrant further work.

## Yoochoose real-workload validation

This comparison measures the complete optimized library at `2503265` against
`main` at `2def10f`, rather than an individual optimization. The new harness and
scripts are common to both revisions. Measurements were made on 2026-11-27:
Windows 11 Home build 26300, Intel Core i9-10900KF (10 cores / 20 logical CPUs),
about 64 GiB RAM, Rust 1.100.0 (`0ef1bc386`), LLVM 23.1.5,
`x86_64-pc-windows-msvc`, release defaults, no native-CPU flags or affinity pinning.
These are measurements on one shared desktop, not hardware-independent speedup
guarantees. No other benchmark, build or profiler ran alongside the runtime sweep.
The project owner reports that earlier experiments with the same code scaled
almost linearly on a Mac M3, while Rust parallel workloads scaled poorly on this
PC. That earlier comparison was not rerun here. Treat this sweep's worker scaling
as a property of this Windows/Intel environment, not evidence of an intrinsic
algorithmic parallelism limit. The logical allocation and traversal counts below
remain independent of that platform behavior.

### Inputs and scientific controls

The existing local `data/yoochoose/processed/clicks_quarter.tsv` contains
8,250,335 clicks. Its local provenance manifest describes CRC32(session ID) mod
4 == 0 sampling of the Yoochoose clicks archive, with source record
`https://zenodo.org/records/7412233` and archive SHA256
`0b7fe252a8fb9327d7063a43f0e993bcdaf130a81c52a188ccd19e99f9c9d839`.
No data was downloaded, overwritten or committed for this comparison. The actual
input TSV SHA256 is
`8bec45068e6ad996480b18bebb50c9f9aa11b2f5a0c27e9fe9c2e5b29a30b4d0`.

`prepare_yoochoose.py` retains complete sessions with at least two clicks, sorts
events stably by timestamp, and preserves repeated items. Sessions ending before
UTC 2014-09-25 form training; sessions ending on or after it form validation.
The prepared training file contains the newest 262,144 eligible sessions
(1,081,041 clicks); validation contains the earliest 512 eligible sessions
(1,882 clicks). Smaller training workloads take suffixes of the training file;
smaller validation workloads take prefixes of validation. Both dimensions are
nested, with no session overlap across splits.

Sessions receive a unique recency rank in `(last timestamp, original session ID)`
order. This benchmark-only tie policy removes randomized fitting choices among
equal timestamps. Dense training IDs and ordered `Dataset::collect_keys` fix
permutations and reduction inputs across processes. This is a controlled
real-session workload, rather than a replay of an uncontrolled HashMap order.
The library's production ordering and mathematical operations are unchanged.

Prepared train/validation SHA256 values are respectively
`affcf700230337fbab9c8b0685b575ef5dee1c2d759bd77d78cb999f3ee1afc4`
and `48d607331d322a55980c2d65b9408874ba2fe39691fc4a6c1573c554be98ca66`.
The saved preparation manifest records these counts and hashes.

Every case uses VMIS m=100, k=20, IDF weight=1; MRR@21, alpha=0.8, empty
product metadata; KMC seed=42; convergence checks every 10 iterations from 100.
Threshold zero forces the stated 120 or 500 iterations, including all convergence
checks. Early-stop behavior is covered by the existing synthetic equivalence
tests; the real sweep does not test decisions near a nonzero stopping threshold.

### Measurement boundaries

Each runtime case runs three fresh processes per revision, serially, alternating
revision order each repeat. A private Rayon pool is initialized and warmed before
timing. `compute_s` includes random-score initialization, permutations, all
iterations, dense reductions, history, convergence and final importance output
construction. `end_to_end_s` additionally includes prepared-file parsing, dataset
construction, model fitting and metric setup; it excludes pool creation and
writing the sorted bit-pattern file. Parsing reads the full prepared files even
for a smaller case. It does not include extracting or preparing the raw archive,
and is not the wall time of the complete command-line application. Filesystem
caches were not flushed. Reported speedups use medians of three samples; raw
samples retain the observed spread. No statistical-significance claim is made.
The tested maximum is 262,144 training sessions, 512 validation sessions, 500
iterations and eight workers, varied across the stated cases rather than as a
full Cartesian product. This does not establish behavior at the full 33-million
click archive scale, with very long sessions, or on another machine.

Runtime binaries use the normal system allocator. Separate `yoochoose_alloc`
builds measure successful allocation/reallocation calls, sum of requested bytes
(full new size for reallocations), and peak additional live requested heap bytes
during `compute_s`. These are logical allocator measurements, not RSS, physical
DRAM bandwidth or bytes copied by the allocator. They exclude input/model memory
already live when compute begins. Allocation timings are instrumentation-affected
and must not be used for speedup claims. Parallel peak memory varies with Rayon
scheduling; one instrumented sample per case is diagnostic rather than a stable
statistical estimate.

### Reproducing the comparison

The scripts require Python 3.11+ and a Windows Rust/MSVC environment with Python's
DLL directory on `PATH` (this crate links PyO3). Use a fresh temporary destination
and the same preprocessed quarter sample identified above. Preparation refuses
to overwrite existing prepared files. Neither snapshot changes the checkout,
its root lockfile, or the input data.

The checked-in root lockfile needs resolver updates with this Cargo version,
and its `ethnum 1.5.0` does not compile with this Rust version.
The benchmark-only [Cargo.lock](yoochoose-results/Cargo.lock) resolves `ethnum`
to 1.5.3. Its exact bytes are copied to **both** snapshots; all builds use
`--locked`. This is a reproducibility workaround, not a performance optimization
or a root dependency update. The retained lock hash is
`6fa78b2c8c7dc1af429cd649e0d422b48de39ed474682d868b80593358c5e615`.
Previously built dependencies permit `--offline`; omit that flag on a machine
that first needs to fetch the locked packages.

From the repository root in PowerShell:

```powershell
$run = Join-Path $env:TEMP ('illoominate-yoochoose-' + [guid]::NewGuid())
# Put the Python installation containing python311.dll on PATH for Rust binaries.
$env:PATH = 'C:/path/to/Python311;' + $env:PATH
python benches/prepare_yoochoose.py data/yoochoose/processed/clicks_quarter.tsv "$run/data"
python benches/prepare_yoochoose_builds.py $run benches/yoochoose-results/Cargo.lock `
  --main 2def10f --feature 2503265 --build --target-dir "$PWD/target" --offline
python benches/run_yoochoose.py $run --mode time --repeats 3
python benches/run_yoochoose.py $run --mode alloc --repeats 1
```

The build helper deliberately runs `cargo clean --release -p illoominate` before
switching revisions in a shared target directory, retaining dependency caches.
An initial allocation sweep without this step reused the wrong library artifact
and was discarded. All reported measurements use clean package rebuilds. Exported
executables live outside the target directory and are hashed in the build manifest.
Do not build or profile alongside the timing sweep. The runner checks finite
outputs, dense IDs and complete result lengths, saves sorted f64 bit patterns,
and records cross-revision equivalence plus within-revision repeatability.

For phase attribution, make a separate instrumented copy **after** the sweeps:

```powershell
python benches/profile_yoochoose.py prepare "$run/feature" "$run/profile"
$env:CARGO_TARGET_DIR = "$PWD/target"
cargo clean --release --manifest-path "$run/profile/Cargo.toml" -p illoominate
cargo rustc --release --offline --locked --manifest-path "$run/profile/Cargo.toml" `
  --bench benchmark_yoochoose -- -o "$run/profile.exe"
$profileExe = (Get-ChildItem "$run/profile-*.exe").FullName
python benches/profile_yoochoose.py measure $profileExe "$run/data" "$run/profile-results"
```

The profiler inserts timers only into the temporary source copy. It retains the
original reduction expression and floating-point operation order. One-worker
measurements avoid overlapping task durations; timer overhead and scheduling
perturbation still apply. Phase results are diagnostic attribution, not the
uninstrumented runtime comparison. Raw inputs, prepared data, binaries and full
bit-pattern files remain outside Git. The small CSVs and manifests in
[`yoochoose-results/`](yoochoose-results/) retain the numerical evidence.

### Dense contribution accounting

Let N be training sessions, V validation **sessions** (each may contain multiple
prediction interactions), and I Monte Carlo iterations. The unchanged kernel
creates V dense `Vec<f64>` contribution buffers of length N per iteration and
performs V−1 elementwise reductions. Each buffer holds 8N bytes: 16 KiB at
N=2,048, 512 KiB at 65,536 and 2 MiB at 262,144. Aggregate concurrent storage
depends on the reduction tree and scheduling; it is not simply V live buffers
or exactly one buffer per worker.

The logical zero-initialization volume is 8NVI bytes. The reductions execute
N(V−1)I additions, with nominal two reads and one write per element:
24N(V−1)I bytes. At 65,536/512/120 this is 30 GiB of logical zeroing plus
89.8 GiB of reduction traffic; at 262,144/128/120 it is 30 + 89.3 GiB. These
counts are independent of hardware and exclude sparse contribution updates,
normalization, histories and recommendation work. They are **not** measured
physical traffic: demand-zero pages, cache reuse, vectorization and allocator
behavior change actual memory transactions.

The existing `left.into_iter().zip(right).map(...).collect()` reduction reuses
the left vector on the tested toolchain (the earlier allocator probe above).
Its main remaining cost is traversing dense zero-heavy arrays, rather than a
new output allocation at every reduction. Replacing `collect()` alone therefore
does not address the structural cost.

### Runtime and memory results

End-to-end seconds are medians of three uninstrumented runs. Reduction is
`1 - feature/main`; all cases include the same fixed random-score initialization.

| Training | Validation | Iterations | Workers | main (s) | Feature (s) | Time reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 32 | 120 | 1 | 0.991 | 0.786 | 20.7% |
| 16,384 | 32 | 120 | 1 | 1.416 | 1.093 | 22.8% |
| 65,536 | 32 | 120 | 1 | 2.489 | 2.020 | 18.8% |
| 262,144 | 32 | 120 | 1 | 9.898 | 9.229 | 6.8% |
| 65,536 | 128 | 120 | 1 | 4.527 | 3.776 | 16.6% |
| 65,536 | 512 | 120 | 1 | 13.775 | 11.411 | 17.2% |
| 65,536 | 32 | 500 | 1 | 26.756 | 9.836 | 63.2% |
| 65,536 | 32 | 120 | 2 | 1.794 | 1.353 | 24.6% |
| 65,536 | 32 | 120 | 4 | 1.596 | 1.191 | 25.4% |
| 65,536 | 32 | 120 | 8 | 1.525 | 1.149 | 24.7% |
| 262,144 | 128 | 120 | 4 | 10.817 | 9.611 | 11.1% |
| 65,536 | 128 | 500 | 4 | 24.274 | 7.533 | 69.0% |

Allocation builds: one sample per revision/case. Calls count allocations plus
reallocations; requested GiB is cumulative traffic through the allocator API.
Peak MiB is additional live requested heap during compute, excluding the model
and loaded inputs. Arrows show main -> feature; these are not RSS measurements.

| Training / validation / iterations / workers | Calls (million) | Requested GiB | Peak MiB |
| --- | ---: | ---: | ---: |
| 2,048 / 32 / 120 / 1 | 2.423 -> 0.215 | 1.69 -> 0.35 | 7.9 -> 1.9 |
| 16,384 / 32 / 120 / 1 | 2.771 -> 0.239 | 2.53 -> 0.80 | 63.1 -> 15.1 |
| 65,536 / 32 / 120 / 1 | 3.454 -> 0.290 | 5.04 -> 2.26 | 252.3 -> 60.3 |
| 262,144 / 32 / 120 / 1 | 5.936 -> 0.488 | 14.91 -> 8.07 | 1009.0 -> 241.0 |
| 65,536 / 128 / 120 / 1 | 7.595 -> 0.776 | 13.56 -> 8.66 | 252.3 -> 60.3 |
| 65,536 / 512 / 120 / 1 | 26.107 -> 2.762 | 48.59 -> 34.32 | 252.3 -> 60.3 |
| 65,536 / 32 / 500 / 1 | 16.748 -> 0.637 | 50.08 -> 8.77 | 1014.3 -> 60.3 |
| 65,536 / 32 / 120 / 2 | 3.454 -> 0.290 | 5.04 -> 2.26 | 252.3 -> 62.2 |
| 65,536 / 32 / 120 / 4 | 3.454 -> 0.290 | 5.04 -> 2.26 | 252.3 -> 65.8 |
| 65,536 / 32 / 120 / 8 | 3.454 -> 0.290 | 5.04 -> 2.26 | 252.3 -> 71.0 |
| 262,144 / 128 / 120 / 4 | 10.225 -> 0.976 | 40.39 -> 31.35 | 1009.0 -> 282.6 |
| 65,536 / 128 / 500 / 4 | 33.046 -> 1.983 | 84.79 -> 34.62 | 1014.3 -> 71.8 |

### Phase profile and remaining work

Three serial feature runs per case; table entries are median fractions of
instrumented compute time. Dense combines allocation/zeroing and dense reduction.
Task includes entry materialization, retrieval, candidate maintenance, metrics
and prediction. History and convergence are measured separately.

| Training / validation / iterations | Compute (s) | Dense | Task | Random score | History push | Convergence | Shuffle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 / 32 / 120 | 0.695 | 0.5% | 79.8% | 17.9% | 0.7% | 0.4% | 0.2% |
| 65,536 / 32 / 120 | 1.791 | 5.9% | 40.2% | 10.8% | 22.6% | 15.7% | 3.5% |
| 262,144 / 32 / 120 | 8.819 | 21.3% | 10.3% | 2.3% | 38.2% | 22.8% | 3.5% |
| 65,536 / 512 / 120 | 11.248 | 15.4% | 60.4% | 15.8% | 4.9% | 2.5% | 0.6% |
| 65,536 / 32 / 500 | 9.750 | 4.6% | 31.2% | 2.0% | 17.9% | 40.9% | 2.7% |

### Scientific equivalence

All single-worker comparisons are bit-for-bit identical, including all three
timing repeats and the separate allocation builds. Across 36 paired timing runs
(3,201,024 final training-session values), six values differ between revisions:
maximum absolute error 5.421010862427522e-20, maximum two ULPs. These occur only
in the two larger four-worker cases. Within-revision timing repeat comparisons
also contain six differing values, at most two ULPs, consistent with scheduling
changing the existing parallel reduction grouping. This is evidence of numerical
agreement on these workloads, not a guarantee of deterministic parallel output.
The allocation sweep has one differing value (one ULP). All 15 instrumented
one-worker profile outputs match their uninstrumented feature outputs exactly.
The comparison CSVs retain every case and repeat, including exact matches;
`output-sha256.json` identifies the uncommitted full timing/allocation outputs.

Threshold zero forces the requested iteration budget, making work comparable.
These runs do not establish identical early stopping near a nonzero threshold,
nor universal equivalence across metrics, datasets or unordered production
inputs. The existing library tests cover bounded-history/reference behavior;
the benchmark does not change floating-point aggregation order.

### Scalability conclusions and next targets

The complete feature reduces end-to-end time in every measured case, by
6.8–69.0%. The 500-iteration cases improve most (63.2% and 69.0%), consistent
with eliminating repeated growth and scans of unbounded histories. Logical
allocation calls fall by about 89–96%; additional peak live requested heap falls
by about 72–94%. At 65,536/32/500/1, peak drops from 1,014 MiB to 60 MiB.
At fixed N, feature peak stays essentially constant between 120 and 500
iterations, while main grows approximately fourfold. This validates the bounded
history structurally as well as through runtime measurements.

Training size still matters strongly: increasing N fourfold from 65,536 to
262,144 at V=32/I=120/one worker increases feature compute from 1.884 to
8.913 seconds (4.73x) and peak from 60 to 241 MiB. Validation size increases
compute from 1.884 to 11.279 seconds (5.99x) for 16x more sessions; interactions,
retrieval difficulty and fixed history/convergence work prevent interpreting
session counts as constant-cost units. Increasing iterations from 120 to 500
(4.17x) increases compute 5.15x: convergence checks begin at iteration 100, so
the longer run performs disproportionately more checks. None of these few
points establishes an asymptotic exponent.

On this PC, feature compute speedups at 2/4/8 workers relative to one worker
are 1.54x/1.79x/1.86x for 65,536/32/120. End-to-end speedup at eight workers is
1.76x. This supports the owner's prior observation of weak scaling on this
machine. It does not explain the difference from the reported M3 behavior:
cross-platform measurements and hardware counters would be required. Do not
change parallel decomposition or aggregation order on this evidence alone.

Dense accumulation warrants a focused follow-up at larger N and V, but not a
wholesale sparse rewrite. At 65,536/512/120, dense contribution allocations alone
request 30 GiB of the feature's 34.32 GiB cumulative requested bytes (87%). Yet
allocation/zeroing plus reduction take only 15.4% of instrumented compute;
even eliminating them entirely would cap serial compute speedup near 1.18x on
this workload. At 262,144/32/120 they take 21.3% (ideal ceiling about 1.27x),
versus just 5.9% at 65,536/32/120. These ceilings exclude secondary cache effects
and are diagnostic bounds, not predicted improvements. Logical traffic volume
alone overstates its runtime importance.

The stronger next target for large training corpora is history layout and
convergence traversal: at 262,144/32/120 they consume 38.2% + 22.8% of compute;
at 65,536/32/500 convergence alone consumes 40.9%. Profile contiguous bounded
history storage or fewer lookups while preserving sample order, means and error
evaluation exactly. At V=512 the retrieval/prediction/metric task instead consumes
60.4%; finer attribution inside that task should precede further workspace work.
For dense buffers, evaluate ordered sparse update materialization or buffer
reuse only with exact-output checks, measured allocation savings and a meaningful
end-to-end win. Skipping/reordering floating-point additions, especially signed
zero handling and parallel grouping, requires explicit scientific validation.
The earlier synthetic sparse-accumulator experiment above already demonstrates
that fewer allocations alone do not justify added complexity. No additional
production algorithm change is justified by this validation alone.

### Verification and scope

The isolated feature release library suite passes all 53 tests with the common
resolved lockfile. The preparation helper was checked for duplicate retention,
stable event sorting, cutoff handling, singleton filtering, source preservation
and refusing output overwrites. Signed ULP comparisons, Python syntax and Rust
harness formatting were checked. The actual snapshot/build helper rebuilt both
revisions in both modes; all snapshot Rust sources match the measured revisions
and prepared corpus hashes were verified. Phase instrumentation's numerical
outputs were checked separately as described above.

These results cover real complete sessions from a quarter sample, training up
to 262,144 sessions, validation up to 512, 120/500 iterations and 1/2/4/8 workers,
not the Cartesian product or full Yoochoose archive. Three timing repeats on a
shared desktop support directional comparisons, not confidence intervals or
cross-machine guarantees. Peak heap excludes loaded inputs/model, allocator
metadata, fragmentation and process RSS. No physical bandwidth, cache counters
or energy measurements were collected. The root dependency resolution remains
unchanged; its Rust 1.100 build issue is separate from these optimizations.

## Bounded history and temporal OTTO follow-up

[History layout and OTTO scalability](efficiency-results/README.md) documents
combined history update/check measurements, bounded dense contribution
accumulation, full temporal click-only OTTO preparation, and independent
training/validation/length/catalog sensitivity cases. It includes allocation
and memory evidence, numerical equivalence, timing regressions and reproducible
commands. The measurement campaign took approximately 10.8 minutes and reached
1,048,576 real training sessions with 1.44 million items. Earlier benchmark
evidence and datasets are preserved.

[Validation and initialization overhead](validation-results/README.md) records
the independent lazy-sequence and seeded-initialization follow-ups, preparation
complexity measurements, OTTO phase results, scientific equivalence checks and
timing regressions. It also records the bounded dynamic scheduling experiment.
