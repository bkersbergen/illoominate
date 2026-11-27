# History layout and OTTO scalability

This follow-up compares feature baseline `162354c` with the source snapshots
identified by SHA-256 in each `campaign.json`. It does not replace or pool the
earlier [main-versus-feature measurements](../scalability-results/README.md),
[Yoochoose measurements](../yoochoose-large-results/README.md), or their inputs.
All measurements use four Rayon workers on the same machine, release builds,
the pinned `../yoochoose-results/Cargo.lock`, and identical inputs and seeds.

## Bounded convergence history

The production history now stores running means by iteration in a 100-row ring.
Updates and convergence checks scan contiguous rows instead of allocating one
100-element vector per training session and gathering through a hash table.
The hash traversal order, sequential cumulative additions, final-sum signed
zero behavior, epsilon, NaN handling, window and stopping formula are retained.
No SIMD instruction set, affinity setting or hardware-specific dependency is
required. History remains O(100N) memory and checks remain O(100N) work.

The benchmark measures **updates plus scheduled checks**, with component times
also recorded. Contributions are a fixed signed, nonzero-mean synthetic fixture;
this isolates history layout rather than modeling the distribution of actual
Shapley values. N is the number of training contributions, H the history sample
count. Checks start at sample 100 and run every ten samples. Each case has two
uninstrumented timings in opposite revision order and one allocation run per
revision. Timing tables use the median of the two timings; their individual
range is in [history/phases.csv](history/phases.csv).

| N | H | Combined before / after (s) | Speedup |
|---:|---:|---:|---:|
| 65,536 | 100 | 0.244 / 0.0461 | 5.29x |
| 65,536 | 1,000 | 5.279 / 0.616 | 8.57x |
| 262,144 | 100 | 2.726 / 0.195 | 13.97x |
| 262,144 | 1,000 | 42.104 / 2.723 | 15.46x |

At N=262,144, H=1,000, updates take 24.315 / 1.643 seconds and
checks 17.788 / 1.080 seconds. Allocation calls fall from 262,235 to 103;
requested allocated bytes fall from 400,556,032 to 214,958,080. Peak additional
live requested heap **increases** from 211,812,352 to 214,958,080 bytes because
the contiguous layout keeps extra index/sum arrays. Whole-process peak working
set falls from 473,325,568 to 446,930,944 bytes, including fixture/setup memory.
This is primarily a locality and allocation-count improvement, not a reduction
in the 100N numeric storage requirement. Buffers stop growing after 100 samples.

All final mean vectors in the 24 runs match bit for bit across revisions and
repeats. Convergence differences remain below the established 1e-12 absolute
tolerance; independently randomized hash traversal can change floating-point
summation order. The production regression oracle shares the original hash
state and checks bitwise agreement against retained samples over 1,003 updates,
including ring wraps, cancellation, zero, NaN and infinity with 1 and 4 workers.

An initial benchmark fixture centered each contribution at zero. Near-zero
final means amplified hash-order rounding into approximately 2.6e-5 absolute
error on a convergence value near 3.6e9, despite identical final mean vectors.
That probe was stopped after two processes; its evidence is retained in
`failed-history-probe.json`. The stable signed fixture avoids this conditioning
problem without relaxing the tolerance. It is not evidence of convergence
accuracy on cancellation-dominated real histories.

## Dense contribution accumulation on OTTO

Each validation session previously produced a zeroed dense N-element vector.
The iteration now divides the validation keys into at most four chunks per
Rayon worker, accumulates each chunk into one dense vector, and reduces vectors
in place. This bounds dense zeroing/reduction work by O(PN), rather than O(VN),
for P workers and V validation sessions. It keeps constant-time contribution
updates and requires no sparse-map lookup or architecture-specific code. The
per-query candidate, prediction and metric calculations are unchanged. Only
floating-point addition grouping changes; the absolute tolerance is 1e-12.
The former collecting reduction may already reuse allocations through Rust's
iterator specialization; the measured allocation saving comes from fewer
session buffers, not an assumption that every former merge allocated.

All cases use m=500, k=50, r=1, MRR@21, alpha=0.8, iteration seed 42 and four
workers. Initialization retains the existing 100 random-scoring passes. Each
case has two timings per revision in opposite order and one allocation run per
revision. Below are median seconds; all timing ranges, load times, allocation
counts and memory measurements are in [otto/phases.csv](otto/phases.csv).

| Training sessions | Validation sessions / prefix queries | Index before / after | Initialization before / after | Iteration before / after |
|---:|---:|---:|---:|---:|
| 65,536 | 128 / 299 | 0.428 / 0.490 | 0.319 / 0.323 | 0.0392 / 0.0452 |
| 262,144 | 128 / 299 | 1.623 / 1.528 | 0.460 / 0.459 | 0.107 / 0.0888 |
| 1,048,576 | 128 / 299 | 5.705 / 5.577 | 0.699 / 0.696 | 0.258 / 0.143 |
| 262,144 | 512 / 1,633 | 1.542 / 1.561 | 3.144 / 3.077 | 0.668 / 0.801 |
| 262,144 | 2,048 / 9,171 | 1.523 / 1.518 | 19.651 / 19.654 | 3.862 / 3.675 |

The million-session corpus contains 26,938,499 clicks and 1,442,652 items;
iteration speed improves **1.80x**. The 262,144-session corpus has 878,085 items.
Increasing training count 16x at fixed queries increases the new iteration time
3.17x and index time 11.38x. These are observed cohort ratios, not asymptotic
complexity estimates: catalog, length and retrieval overlap also change with N.
At fixed N, validation prefixes grow 30.67x and iteration time grows 41.39x;
query lengths and recommendation difficulty vary, so sessions alone do not
describe validation cost.

| Case | Iteration allocation calls before / after | Requested bytes before / after | Peak extra live heap before / after |
|---|---:|---:|---:|
| N=1,048,576, V=128 | 3,754 / 3,642 | 1,119,460,784 / 179,936,688 | 206,618,468 / 97,471,960 |
| N=262,144, V=2,048 | 75,595 / 73,563 | 4,891,915,024 / 630,502,160 | 56,657,740 / 23,718,592 |

At one million sessions, requested bytes decrease 83.9% and phase peak extra
heap decreases 52.8%. Whole-process peak working set stays approximately
1.096 GB: input/index/setup memory dominates that measure. At V=2,048, requested
bytes decrease 87.1% but runtime improves only 4.8%. Allocation savings are
structural; runtime benefits are workload dependent.

Timing regressions are retained: N=65,536/V=128 slows 15.3%, N=262,144/V=512
slows 19.9%, and the long-session case slows 8.3%. Coarse chunks can reduce
load balancing across sessions with unequal query costs; shared-desktop noise
and only two repeats prevent attributing these differences conclusively.
This change trades finer scheduling for bounded dense-buffer work. It is not
a universal runtime improvement. Cost-aware partitioning or worker-local
accumulators are possible follow-ups, requiring their own equivalence and
load-balance evidence rather than more ad hoc thresholds.

| Validation length band | Actual prefix queries (64 sessions) | Iteration before / after (s) | Initialization after (s) |
|---|---:|---:|---:|
| 2–5 clicks | 91 | 0.00853 / 0.00814 | 0.0767 |
| 16–32 clicks | 1,322 | 0.556 / 0.511 | 2.897 |
| 64–128 clicks (observed maximum 126) | 5,403 | 1.748 / 1.892 | 14.803 |

Training is fixed at 65,536 sessions in these length cases. Prefix count and
per-prefix length both increase. Materializing every input/remaining-suffix
pair copies O(L²) items per session; retrieval, sorting neighbors and repeated
prediction/metric evaluation add query-dependent work. Initialization is the
largest measured phase on the longest and largest-validation workloads. No
claim of a measured subroutine-level CPU profile is made here.

| Training item-ID eligibility cap | Actual training items | Training prefixes | Iteration before / after (s) |
|---|---:|---:|---:|
| 262,144 | 18,720 | 58,321 | 0.00387 / 0.00128 |
| 524,288 | 27,408 | 62,431 | 0.00418 / 0.00138 |
| Full catalog | 272,045 | 1,032,052 | 0.0331 / 0.0304 |

These cases fix N=32,768 and the same 128 validation sessions (299 prefixes).
They demonstrate catalog/cohort sensitivity, with the confounds described
below; they do not isolate catalog size. Millisecond timings support only
directional conclusions. The full temporal dataset was prepared, but the
11.55-million-session index was not benchmarked.

All 66 OTTO outputs pass 77 complete-vector revision/repeat/instrumentation
comparisons. The largest absolute difference is 5.421010862427522e-20.
The new multi-session oracle compares batched contributions against separately
evaluated sessions, including unequal lengths, unseen items, two seeds and
1/4 workers. A deliberately incorrect reduction sign makes that oracle fail;
restoring it passes all **54 release library tests**. The independent
history-only snapshot passes 53. All 15 Python tests and production Rust
formatting checks pass; measured snapshot source hashes match the tested source.

## Measurement interpretation

Allocation binaries count allocation/reallocation calls and requested bytes;
reallocation counts the full new request. These are not physical memory traffic
or allocator-reserved bytes. Phase peak extra live heap is maximum requested
live bytes above its entry baseline, not a phase-specific OS working set.
Windows process peak working set and peak commit cover loading, setup, all
phases and output; the history fixture itself contains 101 contribution rows.
Timings come only from binaries without the counting allocator. Tests and data
preparation run outside the serial measurement campaign.

The history campaign took 180.171 seconds and OTTO took 468.984 seconds;
including the stopped initial history probe, measurement took approximately
10.8 minutes. Preparation, compilation, export and verification are excluded.
The longest measured child took about 48 seconds (27 seconds for OTTO).
Hardware is an i9-10900KF,
64 GiB RAM, Windows 11, Balanced power plan and default affinity; see
[hardware.json](hardware.json). This shared desktop and two timing repeats
provide directional evidence, not confidence intervals or cross-machine
guarantees. No hardware counter or physical memory-bandwidth measurements were
collected. The OTTO comparison is incremental against feature baseline
162354c; direct main-versus-feature evidence remains in the linked earlier
campaigns. No new OTTO comparison against main is claimed.

The exporter rechecks saved output hashes, every complete contribution vector,
repeat/instrumentation equivalence and convergence tolerance before producing
compact evidence. Raw phase logs are retained in deterministic gzip files;
individual large vector files remain in the task-owned temporary directory,
with their hashes in records. No full convergence run is performed. A projected
T-iteration cost would be index + initialization + T times iteration cost +
history/check cost; T and end-to-end speedup are not measured here.

## OTTO preparation and task

The local `otto-recsys-train.jsonl` contains 12,899,779 sessions and 216,716,096
events. `prepare_otto.py` keeps click events, preserves repeated clicks, orders
them by `(timestamp, original position)`, and retains complete sessions with at
least two clicks. The cutoff is **2022-08-28 00:00:00 UTC**. Training sessions
end strictly before it; validation sessions start at or after it. The 1,076,061
sessions crossing the boundary (45,718,606 clicks) are excluded rather than
split across sets. The competition test file is unused. No catalog compaction,
item remapping or session truncation is performed.

| Split | Sessions | Clicks | Distinct items |
|---|---:|---:|---:|
| Training | 11,552,268 | 147,117,870 | 1,848,482 |
| Validation | 271,450 | 1,884,478 | 424,928 |

There are 1,098 validation items absent from training; these are retained.
Events retain their chronological order, and sessions are sorted by
`(last click timestamp, original session ID)` with unique recency ranks to make
ties deterministic. The Rust adapter assigns dense training IDs and fixes key
iteration order so both implementations receive identical seeded permutations.
The [preparation manifest](data-manifest.json) contains the raw source hash,
timestamp bounds, complete length histograms and output hashes. SQLite performs
the global ordering on disk. Raw and prepared data stay outside Git; preparation
refuses an existing destination and leaves the source unchanged.

The benchmark retains the existing Illoominate evaluation contract: **each
non-final click prefix predicts the complete remaining click suffix**, with
MRR@21. It is not an immediate-next-click-only metric. Changing that target
would change scientific semantics, so this campaign does not do so. For a
session of L clicks there are L-1 prefix queries; `workload` logs contain training
and validation prefix counts, not raw click counts.

`prepare_otto_cohorts.py` creates bounded, whole-session cohorts from the full
temporal split. Its largest training cohort is the newest 1,048,576 sessions:
26,938,499 clicks and 1,442,652 distinct items. The validation workload takes the
earliest 2,048 sessions. Training-size cases hold the same 128 validation
sessions fixed; validation-size cases hold the same newest 262,144 training
sessions fixed. Length cases hold N=65,536 and V=64 fixed and select the earliest
complete validation sessions with 2–5, 16–32 or 64–128 clicks.

Catalog sensitivity uses the newest 32,768 complete training sessions whose
items all satisfy `aid < 262144` or `aid < 524288`, and compares them with the
unrestricted newest 32,768 sessions, using the same 128 validation sessions.
These caps are **item-ID eligibility bounds, not actual catalog cardinalities**.
Selection also changes length, time and popularity distributions; this is a
descriptive sensitivity experiment, not an independently controlled causal
catalog-size experiment. Actual item counts, query counts and lengths are in
the [cohort manifest](cohorts-manifest.json), raw logs and phase results.

## Reproduce

The history-only production snapshot passes all 53 release library tests; the
Python preparation/export suite passes all 15 tests. A deliberate ring-index
mutation makes the bitwise retained-history oracle fail; restoring the source
restores the complete passing suite. Production Rust formatting and snapshot
source hashes were checked. Tests use the pinned isolated manifests below.

Run from the repository on Windows with Rust/MSVC, Python 3.11, cached pinned
dependencies and sufficient free disk space. Use new output directories:

```powershell
$task = Join-Path $env:TEMP 'illoominate-efficiency-repeat'
$pythonBase = python -c "import sys; print(sys.base_prefix)"
$env:PATH = "$pythonBase;$env:PATH" # PyO3 runtime DLL
python benches/prepare_otto.py D:/data/otto-de_recsys-dataset/otto-recsys-train.jsonl "$task/data"
python benches/prepare_otto_cohorts.py "$task/data" "$task/cohorts"
python benches/build_efficiency.py "$task/builds" history-stable-before --revision 162354c --target "$task/target"
python benches/build_efficiency.py "$task/builds" history-stable-after --target "$task/target"
python benches/build_efficiency.py "$task/builds" iteration-before --revision 162354c --harness benchmark_otto.rs --target "$task/target"
python benches/build_efficiency.py "$task/builds" iteration-after --harness benchmark_otto.rs --target "$task/target"
```

Extract `cases` from the committed history/OTTO `campaign.json` files into two
JSON arrays named `history-matrix.json` and `otto-matrix.json` under `$task`.
Keep all names, labels and args; replace each OTTO input path with
`$task/cohorts/<the same basename>`. The campaigns preserve the exact case
definitions and all input/build hashes. Then run **serially**, with no concurrent
builds, tests or preprocessing:

```powershell
python benches/run_efficiency.py "$task/builds" "$task/history-matrix.json" "$task/history-runs" --budget 600
python benches/run_efficiency.py "$task/builds" "$task/otto-matrix.json" "$task/otto-runs" --budget 1200
python benches/summarize_efficiency.py "$task/history-runs" "$task/history-export"
python benches/summarize_efficiency.py "$task/otto-runs" "$task/otto-export"
python -m unittest discover -s benches -p 'test_*.py'
```

Each child has a 120-second deadline and the runner enforces a campaign budget,
retaining completed records on failure. Input/binary hashing precedes the timed
campaign; vector validation and process startup are included in campaign elapsed
time. Exporting is separate. Avoid Python `-O`: benchmark validation uses
assertions. To run Rust tests against the same resolution, use the isolated
build's manifest with `cargo test --release --offline --locked --lib`, and set
`CARGO_TARGET_DIR` to the same target directory used by the builder. The root
lockfile is unchanged; this campaign does not fix its separately documented
Rust 1.100 dependency compatibility issue.
