# Cumulative implementation scalability: main versus complete feature

This campaign compares `main` at `2def10fd60f8e877d9ba406cb6c07386d1a53e26`
with `feature/hardware-agnostic-performance` at
`2b93123dc57829cf392a402cd4245e7745925736`. These are committed production
sources, including streamed validation, scored-session initialization reuse and
dynamic worker-bounded accumulation. The final evidence commit changes only
benchmarks and documentation. Earlier [Yoochoose](../yoochoose-large-results/README.md),
[scalability](../scalability-results/README.md), [OTTO/history](../efficiency-results/README.md)
and [incremental validation](../validation-results/README.md) evidence is preserved;
its different baselines must not be pooled with this comparison.

The published KMC-Shapley algorithm exploits neighborhood sparsity. The changes
evaluated here are subsequent Rust implementation improvements to allocation,
storage, preparation and scheduling; they are not additional research algorithm
claims. No CPU-specific instruction set, affinity policy or new dependency is
required by the changes.

## Structural bounds

N denotes training sessions, V validation sessions, P Rayon workers, T Monte
Carlo iterations, L clicks in one session and W=min(T,100).

| Operation | Main | Complete feature |
|---|---|---|
| Validation prefix/suffix preparation per session | O(LÂ²) copied elements and retained storage | O(L) preparation and storage; grow one prefix, borrow suffixes |
| Dense contribution zeroing/reduction per iteration | O(VN) total work/allocation traffic | O(min(P,V)N), with at most min(P,V) accumulator tasks |
| Retained Monte Carlo numeric history | O(NT) | O(NW), contiguous running-mean ring |
| One history update | O(N), per-key hash lookup and growing vectors | O(N), contiguous buffers after initial setup |
| One convergence check | O(NT) work and matrix scratch | O(NW) work; read retained rows without history-sized matrix allocation |

Rayon's original reduction could release intermediate vectors as it progressed;
O(VN) allocation traffic is **not** a claim that all V vectors were simultaneously
resident. The feature's dense bound excludes the input data, index, permutation,
result and query workspaces. The 100-row ring is bounded in T, not in N.

Retrieval, candidates, prediction output, preaggregates and iteration permutations
reuse buffers. Seeded initialization still performs all 100 passes in the same
order, but scores each shuffled session once rather than reconstructing scored
prefixes and suffixes for every position. Full initialization and metric/retrieval
work can remain superlinear in session length. The O(L) bound above applies only
to sequence preparation, not complete recommendation or Shapley evaluation.
The owned Dataset API and compatibility defaults remain available and may still
allocate; the streamed bound applies to SessionDataset's visitor path.

## Method and interpretation

Each case has two uninstrumented release timing runs per revision in opposite
revision order, then one separate counting-allocator run per revision. Tables
use the median of the two times; CSV files retain both extrema. This small,
bounded campaign does not provide confidence intervals or universal speedups.
The host is an Intel i9-10900KF (10 cores/20 logical processors), 64 GiB RAM,
Windows 11, Balanced power plan, default affinity and **four Rayon workers**.
Exact host details are in [hardware.json](hardware.json). Compilation uses
Rust 1.100.0/MSVC, identical pinned dependencies and release defaults without
CPU-specific RUSTFLAGS. No builds, tests or preparation run alongside timed cases.

OTTO phases separate loading, validation preparation, index construction, 100-pass
random-score initialization and **one** Monte Carlo iteration (seed 42, iteration
1). VMIS uses m=500, k=50, r=1; the metric is MRR@21, alpha=0.8. The standalone
preparation pass is diagnostic: iteration still prepares its own sequences, so
adding those two phase times would double-count preparation. The public standalone
iteration allocates its initial permutation/index; production additionally reuses
them across iterations. This campaign does not measure that repeated-call saving.
No computation runs until convergence, and no current-branch end-to-end speedup
is inferred by multiplying phase ratios or projecting iterations.

Allocation calls include alloc, alloc_zeroed and realloc; requested bytes count
the full new request on realloc. These are traffic, not physical RAM or unique
objects. Peak extra live requested heap is the increase over phase-entry live
heap in the instrumented run, excluding allocator overhead. Process peak working
set and commit come from separate uninstrumented runs and include fixture/data,
index, all phases and output. They are whole-process high-water observations,
not attributable to a particular phase; CSV repeats the same process peak on
each phase row. Instrumented times are retained but excluded from timing tables.

## Cumulative OTTO measurements

All pairs below are **main / feature**. [otto/phases.csv](otto/phases.csv)
contains absolute seconds, timing ranges, allocation counts, requested bytes,
phase extra live heap, and process memory for every phase of every workload.

| Case (N / V) | Index (s) | Initialization (s) | One iteration (s) | Iteration ratio main/feature |
|---|---:|---:|---:|---:|
| 65,536 / 128 | 0.427 / 0.436 | 0.329 / 0.319 | 0.049 / 0.037 | 1.34x |
| 262,144 / 128 | 1.531 / 1.528 | 0.475 / 0.503 | 0.123 / 0.075 | 1.64x |
| 1,048,576 / 128 | 5.549 / 5.623 | 0.718 / 0.774 | 0.358 / 0.121 | 2.97x |
| 262,144 / 512 | 1.588 / 1.513 | 3.110 / 3.139 | 0.744 / 0.561 | 1.33x |
| 262,144 / 2,048 | 1.531 / 1.561 | 19.846 / 19.699 | 4.207 / 3.311 | 1.27x |
| Short: 65,536 / 64 | 0.426 / 0.421 | 0.078 / 0.077 | 0.010 / 0.008 | 1.27x |
| Medium: 65,536 / 64 | 0.425 / 0.426 | 2.932 / 2.888 | 0.582 / 0.457 | 1.27x |
| Long: 65,536 / 64 | 0.422 / 0.458 | 14.991 / 14.799 | 1.979 / 1.737 | 1.14x |

These eight cases show iteration improvements of 1.14-2.97x on this host. The
million-session main timing ranges from 0.316 to 0.401 s, versus 0.119-0.122 s
for feature. Two repeats are too few to characterize scheduling noise.
Index construction is structurally unchanged: identical allocation counts and
requested bytes, with timing variation (including a slower feature long-case
index). Initialization is largely neutral: at N=262,144/V=128 it is 5.9% slower,
and at N=1,048,576 it is 7.8% slower. This campaign therefore does not establish
an initialization runtime improvement. Its allocation calls fall about 22-32%,
but requested bytes can increase (e.g. 3.273 to 3.470 GB at N=65,536/V=128).
The unchanged random-prediction work still dominates large validation workloads.
GB here is decimal; GiB below is binary.

| Case | Iteration allocation calls | Requested iteration GiB | Peak extra live iteration MiB |
|---|---:|---:|---:|
| 65,536 / 128 | 98,342 / 2,705 | 0.693 / 0.023 | 10.06 / 3.96 |
| 262,144 / 128 | 152,794 / 2,939 | 1.400 / 0.036 | 41.40 / 12.22 |
| 1,048,576 / 128 | 187,592 / 3,140 | 2.534 / 0.074 | 164.04 / 45.22 |
| 262,144 / 512 | 1,022,361 / 12,707 | 9.685 / 0.132 | 50.02 / 12.61 |
| 262,144 / 2,048 | 6,389,608 / 56,317 | 59.143 / 0.561 | 49.96 / 13.14 |
| Short: 65,536 / 64 | 24,111 / 1,260 | 0.154 / 0.012 | 9.59 / 3.51 |
| Medium: 65,536 / 64 | 863,479 / 3,307 | 7.383 / 0.031 | 12.42 / 4.36 |
| Long: 65,536 / 64 | 4,484,028 / 9,981 | 28.279 / 0.053 | 13.27 / 4.63 |

At one million sessions, iteration allocation traffic falls from 2,720,635,264
to 79,223,824 requested bytes (97.1%), calls from 187,592 to 3,140 (98.3%), and
extra live requested heap from 172,007,032 to 47,421,300 bytes (72.4%).
Whole-process peak working set is effectively unchanged, 1.021 / 1.020 GiB,
because loading/index storage dominates this single-iteration process; process
peak commit is 1.042 / 1.041 GiB. At N=262,144/V=2,048 process working set is
350.38 / 350.21 MiB. These measurements support lower iteration scratch usage,
not a corresponding reduction in complete-process resident memory.

The preparation-only comparison exposes length-dependent copying. All cases
visit the same prefixes/suffixes; actual length ranges are 2-5, 16-32 and 64-126.
These very short standalone timings are descriptive, not robust microbenchmark
speedup estimates.

| V=64, N=65,536 | Preparation (microseconds) | Allocation calls | Requested bytes | Peak extra live bytes |
|---|---:|---:|---:|---:|
| Short | 25.1 / 11.5 | 429 / 129 | 20,608 / 4,192 | 848 / 400 |
| Medium | 319.8 / 24.6 | 5,533 / 129 | 1,123,328 / 43,584 | 18,176 / 1,264 |
| Long | 2277.2 / 38.5 | 21,990 / 129 | 16,055,680 / 174,176 | 260,416 / 4,272 |

All 48 OTTO runs passed validation: 56 full-vector comparisons across revisions,
repeats and instrumentation, of which 32 are entirely bitwise equal. The observed
maximum absolute difference is 3.47e-18, below 1e-12. ULP differences can be large
for near-zero values and are retained in the raw comparisons; the acceptance
criterion is the declared absolute tolerance. Preparation checksums also agree
across all six runs per case. No accuracy metric or target semantics were changed.

## Separate history and convergence measurements

The deterministic synthetic history fixture represents dense, signed contributions
with a nonzero mean. It cycles 101 distinct rows, with N=65,536 or 262,144 and
H=100 or 1,000 completed updates. Generation occurs outside the measured phases.
History timing includes construction and all H updates. Convergence timing is
**three checks of the completed history**, reported together, not one check or
checks after every update. This isolates history costs from recommendation work.
These fixtures are not a measured OTTO convergence trajectory.

All pairs are main / feature; full allocation and memory records are in
[history/phases.csv](history/phases.csv).

| N / H | All history updates (s) | Three convergence checks (s) | Process peak working set (MiB) |
|---|---:|---:|---:|
| 65,536 / 100 | 0.186 / 0.044 | 0.408 / 0.0094 | 284.15 / 111.61 |
| 65,536 / 1,000 | 1.865 / 0.350 | 4.365 / 0.0089 | 2111.48 / 111.22 |
| 262,144 / 100 | 1.730 / 0.182 | 2.023 / 0.0368 | 1109.47 / 426.19 |
| 262,144 / 1,000 | 16.683 / 1.571 | 21.956 / 0.0355 | 8422.36 / 426.19 |

For N=262,144/H=1,000, history requested allocation bytes fall from
4,303,880,208 to 217,581,936, with calls falling from 2,359,297 to 105.
The three convergence checks request 32,780,169,168 bytes on main and zero on
feature. Peak extra live requested heap for history is 2,164,785,168 /
217,581,936 bytes and for convergence 6,306,708,368 / zero bytes.
The process peaks include the input fixture and convergence scratch, so they
must not be interpreted as just retained numeric history. The feature ring's
storage and check cost stop growing beyond 100 rows, while update work still
grows with H. These isolated ratios do not imply an end-to-end Shapley speedup.

All 24 history runs passed validation. All 28 final mean-vector comparisons are
bitwise equal. Maximum convergence-result difference is 2.08e-15, below 1e-12.
Across both campaigns there are 72 runs and 84 full-vector comparisons, 60
bitwise equal; execution totals 627.344 seconds (10.46 minutes), excluding builds,
exports and tests. No full computation to convergence was run.

## Data and scientific semantics

The existing temporal, click-only OTTO files were reused without downloading or
preparing data. Source: `D:/data/otto-de_recsys-dataset`. The
[source manifest](../efficiency-results/data-manifest.json) records the raw hash,
timestamp bounds and split; the [cohort manifest](../efficiency-results/cohorts-manifest.json)
records all cohort hashes and length distributions. Cross-boundary sessions are
excluded at the 2022-08-28 UTC split. The largest training cohort contains the
newest 1,048,576 complete sessions (26,938,499 clicks; 1,442,652 distinct items).
Smaller training cases use its newest N sessions, with the same first 128
validation sessions. Validation-size cases hold N=262,144 fixed. Length cases
hold N=65,536 and V=64 fixed, using the earliest eligible validation sessions.

Each non-final prefix predicts the **complete remaining suffix**, preserving the
existing evaluation contract rather than changing to immediate-next-click targets.
Adapters fix dense key order and recency ranks so both revisions see identical
seeded permutations; production HashMaps remain randomized. Comparisons use full
contribution vectors, not just aggregate checksums, with absolute tolerance 1e-12
for changed floating-point reduction order. Bitwise agreement is preferred.

## Reproduce and audit

Use new temporary directories and the already prepared cohorts. Do not regenerate
them if their SHA-256 hashes match the committed campaign. On Windows/MSVC with
Python 3.11 and cached dependencies:

```powershell
$task = Join-Path $env:TEMP 'illoominate-cumulative-repeat'
$pythonBase = python -c "import sys; print(sys.base_prefix)"
$env:PATH = "$pythonBase;$env:PATH"
python benches/build_efficiency.py "$task/builds" main --revision 2def10fd60f8e877d9ba406cb6c07386d1a53e26 --harness benchmark_cumulative.rs --target "$task/target"
python benches/build_efficiency.py "$task/builds" feature --revision 2b93123dc57829cf392a402cd4245e7745925736 --harness benchmark_cumulative.rs --target "$task/target"
python benches/build_efficiency.py "$task/history-builds" main --revision 2def10fd60f8e877d9ba406cb6c07386d1a53e26 --harness benchmark_cumulative_history.rs --target "$task/target"
python benches/build_efficiency.py "$task/history-builds" feature --revision 2b93123dc57829cf392a402cd4245e7745925736 --harness benchmark_cumulative_history.rs --target "$task/target"
```

Extract each committed `otto/campaign.json` and `history/campaign.json`'s `cases`
array into `$task/otto-matrix.json` and `$task/history-matrix.json`. Keep names,
labels and args unchanged; replace OTTO input paths with the existing cohort
directory and identical basenames. The runner hashes all inputs and executables.
Run serially, without Python `-O` (validation uses assertions):

```powershell
python benches/run_efficiency.py "$task/builds" "$task/otto-matrix.json" "$task/otto-runs" --budget 1350
python benches/run_efficiency.py "$task/history-builds" "$task/history-matrix.json" "$task/history-runs" --budget 600
python benches/summarize_efficiency.py "$task/otto-runs" "$task/otto-export"
python benches/summarize_efficiency.py "$task/history-runs" "$task/history-export"
python -m unittest discover -s benches -p 'test_*.py'
$env:CARGO_TARGET_DIR = "$task/target"
cargo test --release --offline --locked --manifest-path "$task/builds/feature/Cargo.toml" --lib
```

Each child has a 120-second timeout; the campaign budgets cap rather than require
execution time. The exports retain exact commands, revision/source/harness/lock/
binary hashes, input hashes, raw stdout/stderr compressed losslessly, individual
measurement records, vector hashes and validated full-vector comparison results.
Full vectors stay outside Git and can be regenerated. Exports independently
recheck all runs, hashes, phase schemas, vector lengths and numerical tolerances.

The repository's root Cargo.lock cannot build unchanged with installed Cargo/
Rust 1.100: locked resolution needs updating, and ethnum 1.5.0 is incompatible.
Both revisions instead use the same previously pinned
[benchmark Cargo.lock](../yoochoose-results/Cargo.lock), SHA-256
`6fa78b2c8c7dc1af429cd649e0d422b48de39ed474682d868b80593358c5e615`,
including ethnum 1.5.3. The helper copies source into an isolated manifest and
cleans the Illoominate package before each revision build to prevent stale
shared-target artifacts. Production dependency files are unchanged. This is
reproducible benchmark evidence under that resolution, not proof the root locked
build or published wheel builds on all supported platforms. Python's base
directory must be on PATH for the linked Python DLL.

## Final review and verification

The cumulative production delta against main was reviewed for seeded behavior,
complete-suffix targets, buffer reset and reuse, bounded accumulator scheduling,
ring wraparound and numerical behavior, API compatibility and temporary artifacts.
No production correction was needed. Existing public owned APIs and default
fallbacks remain available; Python bindings are unchanged. Previous benchmark
artifacts and datasets are preserved.

Fresh verification: 54 Rust library tests passed in the isolated release build
with the pinned benchmark resolution; all 16 Python benchmark-tooling tests
passed. These Python tests do not constitute a wheel or Python API integration
suite. Formatting passed for all production Rust files changed against main and
both new harnesses. Whole-tree `cargo fmt --all -- --check` still reports existing
formatting in `scalability_support.rs`, `benchmark_history_updates.rs`,
`benchmark_scalability.rs`, `benchmark_yoochoose.rs` and `src/nbr/tifuknn/mod.rs`.
Historical measured harnesses were not reformatted. Root
`cargo test --locked --offline --lib` fails at lockfile resolution before compiling;
the isolated pinned build above passes. No dependency changes were introduced.

Remaining limits include the single host and worker count, two timing repeats,
synthetic rather than full-run history, dense session-ID assumptions inherited
from main, and floating-point sensitivity of relative convergence near zero.
The 1e-12 criterion verifies these fixtures, not every possible dataset or a
universal identical stopping iteration. Full convergence, other platforms and
wheel packaging remain outside this bounded campaign.
