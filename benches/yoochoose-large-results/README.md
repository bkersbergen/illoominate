# Yoochoose large-workload evidence (partial campaign)

This directory records a declared large-workload comparison of `main` with
`feature/hardware-agnostic-performance`. The matrix is in `matrix.json`.
The campaign was stopped at the owner's request because the full matrix would
take too long. Two workloads completed every timing repeat, allocation run and
numerical check. The other six remain incomplete; they are retained in the
original matrix and `coverage.csv`, rather than removed after observing results.
No additional benchmark runs were performed after the owner chose to finish
with completed evidence. `export.json` explicitly marks this export incomplete.

## Completed results

Both workloads use 2,048 validation sessions, 120 fixed iterations, four workers,
`m=500`, `k=50` and seed 42. Times are medians of three uninstrumented runs;
peak working set is the maximum of those runs. Reduction is `1 - feature/main`.

| Training sessions | Main seconds | Feature seconds | Runtime reduction | Main peak GiB | Feature peak GiB |
|---:|---:|---:|---:|---:|---:|
| 262,144 | 112.2 | 103.2 | 8.0% | 1.07 | 0.39 |
| 1,048,576 | 365.5 | 356.5 | 2.5% | 4.24 | 1.53 |

The baseline timing ranges are 112.017–112.668 and 364.906–366.457 seconds;
feature ranges are 102.911–103.519 and 356.482–356.662 seconds. On this host,
the observed runtime gain decreases at the larger training size. A fourfold
increase in training sessions increases median end-to-end time by 3.26x on
main and 3.45x on feature. This includes a changed chronological item distribution
and fixed loading costs; two points do not establish asymptotic complexity.
Peak working set falls by 63.5% and 63.8%, respectively.

| Training sessions | Main allocation calls | Feature allocation calls | Reduction | Main requested GiB | Feature requested GiB |
|---:|---:|---:|---:|---:|---:|
| 262,144 | 345,572,953 | 11,870,117 | 96.6% | 824.96 | 528.14 |
| 1,048,576 | 367,321,354 | 12,728,139 | 96.5% | 2,299.60 | 1,969.46 |

Allocation counts improve much more than runtime. Cumulative requested bytes
still grow substantially with training size; fewer allocator calls do not
eliminate the unchanged dense contribution work. Additional peak live requested
heap during computation falls from 0.99 to 0.31 GiB and 3.94 to 1.30 GiB.
These allocation measurements exclude the already loaded corpus and fitted model.

All eight paired outputs and twelve within-revision repeatability comparisons
pass the declared 1e-12 absolute tolerance over every training-session value.
The maximum observed absolute difference is 2.168404344971009e-19, with maximum
137 ULPs for very small values. All completed runs execute exactly 120 iterations.
The six timing pairs compare 3,932,160 values; allocation pairs add 1,310,720.

These measurements support modest backend runtime improvements and substantial
memory/allocation improvements for the two completed workloads. They **do not**
establish performance at full eligible training size, scaling with validation
size or iteration budget, full computation until convergence, or a workload
whose baseline exceeds 30 minutes. Those parts of the original goal remain
unmeasured. The archive was fully prepared, but the full training workload was
not run. The interrupted 8k-validation baseline has no final attribution or
runtime result and is excluded from performance aggregates.

## Original declared matrix and coverage

| Workload | Training sessions | Validation sessions | Iteration budget | Stopping threshold | Status |
|---|---:|---:|---:|---:|---|
| train-262k | 262,144 | 2,048 | 120 | 0 (fixed) | Complete: 8 runs |
| train-1m | 1,048,576 | 2,048 | 120 | 0 (fixed) | Complete: 8 runs |
| valid-8k | 1,048,576 | 8,192 | 120 | 0 (fixed) | First baseline interrupted |
| valid-32k | 1,048,576 | 32,768 | 120 | 0 (fixed) | Not started |
| iterations-500 | 1,048,576 | 2,048 | 500 | 0 (fixed) | Not started |
| iterations-2000 | 262,144 | 2,048 | 2,000 | 0 (fixed) | Not started |
| train-full | 7,862,697 | 2,048 | 120 | 0 (fixed) | Not started |
| convergence | 262,144 | 8,192 | 5,000 cap | 0.05 | Not started |

## Method

The input is the existing `yoochoose-clicks.dat.zip` archive, SHA256
`0b7fe252a8fb9327d7063a43f0e993bcdaf130a81c52a188ccd19e99f9c9d839`.
Preparation preserves complete sessions, repeated clicks, original item IDs,
unseen validation items and millisecond event order. Sessions with fewer than
two clicks are excluded. The temporal split uses session end time at
2014-09-25 00:00:00 UTC. The full export has 7,862,697 training sessions
(31,205,141 clicks) and 127,321 validation sessions (539,092 clicks).
Session recency is a unique rank of (end timestamp, original session ID).
Each workload takes the newest training sessions and earliest validation
sessions from that split; corpora are nested and never sampled independently.
These are chronological corpus slices, not population-random estimates.

The host has an Intel Core i9-10900KF (10 physical / 20 logical cores),
63.9 GiB RAM and Windows 11 Home build 26300, with Balanced power policy and
no core affinity. Both snapshots use rustc 1.100.0 (0ef1bc386, LLVM 23.1.5),
the MSVC target, the same pinned dependency lockfile, default release settings
and no environment Rust flags. Separate allocation builds enable the same
counting allocator on both revisions. Hardware and build manifests retain exact details.

The model is VMIS-kNN with retrieval sample `m=500`, neighborhood `k=50`,
decay 1.0, MRR, recommendation length 21 and seed 42. Every nonterminal
session prefix is evaluated against its remaining items. Four Rayon workers
execute each computation. Processes run serially. Both revisions use the same
prepared files, harness, dependency lockfile, compiler, release profile and
arguments. Package artifacts are cleaned between revision builds to prevent
Cargo reusing an rlib from the other source tree. See `campaign.json` for the
exact revision and binary identities, and `hardware.json` for the host.
The retrieval sizes match the repository's VMIS configuration in
`data/nowplaying1m/processed/config.toml`; the recommendation length follows
the existing KMC implementation. The convergence threshold is stricter than
the Python API's default 0.1.

Each workload has three uninstrumented timing runs per revision. Order
alternates main/feature, feature/main, main/feature. No pilot result enters
these aggregates. The summary uses median end-to-end seconds, with all runs
available in `results.csv`. End-to-end includes loading, model fit, random
score estimation, all permutations and convergence checks, and creation of
the final attribution map. This measures the Rust backend harness; Python
DataFrame conversion and Python API overhead are outside its scope.
It excludes archive preparation, compilation,
Rayon pool initialization, sorting/writing final attributions and process
teardown. `process_wall_s` additionally includes those process-level costs.
The loader scans the full prepared files but parses only the selected sessions.
There is no deliberate cold-cache flush; repeated runs use the OS cache.

Windows process high-water counters are observed every 100 ms: peak working
set and peak private commit cover loading, fit and computation, with process
overheads. The counters preserve peaks between polls; a peak during the final
unobserved interval can still be missed. The table reports the maximum working
set across the three timing runs, not a selected minimum. Allocation counting
uses separate binaries and one additional run per revision per workload.
Counts, cumulative requested bytes and peak extra live requested bytes cover
the computation phase only. Reallocation requests count as allocation calls
and contribute their entire new size. Requested bytes are not resident bytes;
allocator bookkeeping and fragmentation are excluded. Instrumented runtimes
must not be substituted for uninstrumented timing results.

Fixed-budget cases use threshold zero, so both execute every declared iteration.
The unexecuted convergence case specifies the production stopping rule: threshold 0.05, minimum 100,
check every 10, cap 5,000. The exporter requires both revisions to actually
converge at the same iteration; a capped run cannot satisfy this requirement.
The stopping statistic measures changes in trailing running means, normalized
per training session and averaged over sessions. Near-zero attributions use
a 1e-12 denominator floor. It is not a confidence interval or an independent
guarantee of Shapley estimation accuracy; many inactive training sessions can
dilute the average. Fixed-budget comparisons isolate performance from stopping.

## Numerical checks

Every main/feature pair compares all training-session attributions, requires
finite values and matching iteration counts, and records non-bitwise matches,
maximum absolute error and maximum ULP distance. The acceptance budget is
1e-12 absolute per attribution: MRR utility is bounded in [0,1], and this
budget is far below practically meaningful utility changes. Relative error
is unstable for zero or near-zero Shapley values. This is an implementation
equivalence check, not an assertion of 1e-12 Monte Carlo estimation accuracy.
The exporter also checks repeatability within each revision and between
timing and allocation builds. Floating reduction and randomized map traversal
can change low bits; seeds alone do not imply bitwise identity.

## Reproduce (PowerShell)

Run from the repository root, with Rust/MSVC and Python 3.11 or later available.
Use a new task directory outside the repository; keep the original archive.
The pinned lockfile is the one already checked in for the earlier campaign.
The collector currently requires Windows. Other operating systems need their
own equivalent process high-water collector, and cannot be compared as if
measured on this host.

```powershell
$run = Join-Path $env:TEMP ('illoominate-yoochoose-' + [guid]::NewGuid())
python benches/prepare_yoochoose_full.py data/yoochoose/raw/yoochoose-clicks.dat.zip "$run/data"
python benches/prepare_yoochoose_builds.py "$run/builds" benches/yoochoose-results/Cargo.lock --main 2def10fd60f8e877d9ba406cb6c07386d1a53e26 --feature 3d590cdf7434725f3d381504a8d3f43d6f4c3360 --build
python benches/run_yoochoose_large.py "$run/builds" "$run/data" benches/yoochoose-large-results/matrix.json "$run/campaign"
python benches/summarize_yoochoose_large.py "$run/campaign" "$run/evidence"
```

The commands above execute the **entire original matrix**, which can take many
hours on this host. To reproduce only the completed coverage, write a new matrix
containing the first two entries of `matrix.json` and pass that file to the
runner:

```powershell
$completedMatrix = Join-Path $run 'completed-matrix.json'
@(Get-Content benches/yoochoose-large-results/matrix.json -Raw | ConvertFrom-Json | Select-Object -First 2) | ConvertTo-Json -Depth 10 | Set-Content $completedMatrix
python benches/run_yoochoose_large.py "$run/builds" "$run/data" $completedMatrix "$run/completed-campaign"
python benches/summarize_yoochoose_large.py "$run/completed-campaign" "$run/completed-evidence"
```

To export this interrupted campaign, use the same summarizer with
`--completed-only`. Its default rejects missing cases. Partial mode selects by
file completeness, retains the entire declared matrix and marks missing coverage;
it does not relax numerical or convergence requirements for included workloads.

The runner resumes completed runs only with identical campaign metadata and
matching input, binary and output hashes. It retains full attribution files
outside the repository. Compact exports preserve their hashes, per-run
records, completed stdout/stderr logs (in `logs.json.gz`) and equivalence tables.
`incomplete-logs.json.gz` retains interrupted logs separately, without treating
their intermediate progress as benchmark results.
`summary.csv` retains minimum, median and maximum runtimes, memory peaks and
allocation totals; `allocation-table.md` displays the separate allocation runs.
The preparation database and source archive are preserved.

## Scope and limitations

The declared matrix varies training size, validation size and iteration budget
while holding retrieval parameters and compute workers fixed. Only its first
two cases completed. Full eligible training and the planned largest validation
slice of 32,768 sessions were not measured. Completed validation coverage is
2,048 of 127,321 sessions (1.6%). Chronological slices differ in item
distribution as well as size, so scaling is empirical rather than a pure
complexity experiment. One host, one dataset, one seed and three timing repeats
do not establish hardware independence, significance across systems, or
generalization to other recommender models or metrics. Balanced power policy,
OS scheduling, thermal state and background activity remain potential noise.
Both completed cases are reported, including the smaller 2.5% improvement.
The unexecuted matrix and interrupted run remain visible. No result is inferred
from an unfinished run, and this partial campaign does not satisfy the original
full-scale/convergence success criteria.

## Verification

The isolated feature release library suite passed all 53 tests with the common
lockfile. Six Python behavioral tests cover chronological preparation, complete
event retention, source preservation, overwrite refusal, duplicate-group rejection,
complete exports, recomputed equivalence, missing coverage, partial-export disclosure and rejection of
capped runs as convergence evidence. The exporter verifies retained output hashes
and recomputes paired and within-revision equivalence. An independent audit checked
input/archive, binary, harness and lockfile hashes, all 16 records against retained
logs, and 111 snapshot source files against their revisions modulo Git line endings.
Production Rust sources were unchanged by this benchmark campaign.
