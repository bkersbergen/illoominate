# Bounded scalability evaluation

Measured on 2026-11-27: `main` at
`2def10fd60f8e877d9ba406cb6c07386d1a53e26` versus
`feature/hardware-agnostic-performance` at
`693acdbcfaa9a3aec18d628c3f0eeb933d794f9f`. This campaign adds benchmark tools
and evidence; it changes no production algorithm or dependency resolution.

The supplied dataset is useful for large, inexpensive scaling experiments.
Yoochoose provides a stronger independent check of session diversity. Use both:
this campaign isolates phases and workload axes, while the existing
[full-archive Yoochoose evidence](../yoochoose-large-results/README.md) measures
262k/1m training sessions over 120 iterations. The protocols differ, so their
speedups must not be pooled. No additional full convergence run was performed.

## Dataset and comparability

Source: `D:\git\serenade\target\scaled-local-100x-10x-items`. Its supplied manifest
describes whole-session replication by 100 with globally unique session IDs and
10 disjoint copies of the item catalog. Train/validation/test remapping is
consistent; timestamps and event order are unchanged. It contains **no new
session patterns**. The manifest identifies the original source as `D:\data`;
it does not establish that this is Yoochoose, so this report makes no such claim.

| Split | Original sessions | Scaled sessions | Scaled clicks | Scaled distinct items |
|---|---:|---:|---:|---:|
| Training | 23,753 | 2,375,300 | 11,360,100 | 180,090 |
| Validation | 330 | 33,000 | 145,100 | 9,950 |

The test split is unused and untouched. Preparation preserves the supplied
splits, item identities, repeated clicks and complete sessions. It sorts events
by `(timestamp, item)` as the Rust loader does, sorts sessions by
`(last timestamp, original session ID)`, and substitutes unique recency ranks to
resolve timestamp ties consistently. Dense IDs and sorted dataset keys ensure
the same seeded permutations on both revisions despite randomized HashMaps.
Training subsets take the newest N complete sessions; validation subsets take
the earliest V complete sessions. Input and prepared hashes and the original
manifest are embedded in [campaign.json](campaign.json).

Training scalability fixes V=512; validation scalability fixes N=262,144, with
the training-axis point providing V=512. V counts validation **sessions**, each
evaluated at every non-final prefix. Actual prefix-query counts are:

| Validation sessions | Prefix queries |
|---:|---:|
| 512 | 2,112 |
| 2,048 | 6,048 |
| 8,192 | 35,592 |
| 32,768 | 111,340 |

Larger chronological subsets change item coverage and prefix difficulty as
well as size. The 65,536/512 case produces an all-zero contribution vector;
retain it for transparency, but exclude it from representative recommendation
speedup claims. The larger training points have 89, 1,261 and 1,997 nonzero
session contributions. Validation-axis points have 361, 3,242 and 11,319.
Replicated patterns and sparse overlap limit generalization to diverse natural
corpora. These few points do not establish an asymptotic exponent.

## Protocol and measurements

Release builds use the same manifest, compiler and pinned
[resolved lockfile](../yoochoose-results/Cargo.lock), leaving repository
dependencies unchanged. This retains the previously documented Rust 1.100
dependency workaround. Each revision is built from a Git source snapshot;
the package is cleaned before switching revisions to prevent stale rlib reuse.
Executable, source-harness, history-source and lockfile hashes are recorded.
`scalability_harness_sha256` identifies this harness; the inherited
`harness_sha256` field identifies the older Yoochoose harness used by the shared
snapshot-preparation helper.
The feature convergence helper is included from the checkout only after
checking it matches the selected snapshot.

Both revisions use four Rayon workers, seed 42, iteration number 1, VMISKNN
`m=500`, `k=50`, decay=1, MRR length=21, alpha=0.8 and empty product metadata.
Each process separates loading, index construction, initialization and exactly
one public `one_iteration_dataset` call. Initialization is the existing
100-pass randomized baseline scoring (its internal seeds are 1 through 100).
The iteration excludes history updates,
convergence, final aggregation and output serialization. Its public wrapper
includes permutation/inverse-index construction; the production feature loop
can reuse those buffers across iterations.

Each case has two fresh uninstrumented timing processes per revision, alternating
main/feature then feature/main, and one separate allocation process per revision.
Tables report medians of the two timings; [phases.csv](phases.csv) retains
min/max. No confidence interval is inferred from two repeats. Loading scans the
entire prepared file to count rows before selecting a subset, so its time must
not be interpreted as proportional to N. No cold-cache claim is made.

The counting System allocator records allocation/reallocation calls, cumulative
requested bytes (reallocation counts the full new request), and maximum live
requested bytes above the live heap at phase entry, clamped at zero. This last
quantity excludes the preexisting dataset/model and allocator overhead and is
not an exclusive accounting of phase-owned objects. Allocation-instrumented
timings are excluded from runtime comparisons.

Windows process peak working set and peak commit are collected via OS high-water
counters, sampled every 100 ms. They cover the entire process, including loading,
index, initialization and any history fixture, rather than individual phases.
The repeated process peaks in CSV rows are the same process-level measurement.
The collector can miss a final high-water update between its last successful
query and exit. Thread scheduling and Rayon reduction partitioning can vary
live memory and allocation counts.

Host: i9-10900KF, 10 cores/20 logical processors, 64 GiB RAM, Windows 11 Home
10.0.26300, Balanced power plan, default affinity. Compiler: rustc 1.100.0
(`0ef1bc386`, LLVM 23.1.5), x86_64-pc-windows-msvc. See
[hardware.json](hardware.json) and the build section of campaign.json.

## Runtime scaling

Seconds, main / feature; index and initialization occur once per process.

| Training N | Validation V | Index | Initialization | One MC iteration |
|---:|---:|---:|---:|---:|
| 65,536 | 512 | 0.055 / 0.054 | 0.145 / 0.143 | 0.0117 / 0.0127 |
| 262,144 | 512 | 0.303 / 0.270 | 0.204 / 0.193 | 0.137 / 0.127 |
| 1,048,576 | 512 | 1.199 / 1.179 | 0.768 / 0.738 | 0.671 / 0.730 |
| 2,375,300 | 512 | 2.713 / 2.732 | 1.285 / 1.300 | 1.650 / 1.583 |
| 262,144 | 2,048 | 0.260 / 0.254 | 0.673 / 0.630 | 0.479 / 0.496 |
| 262,144 | 8,192 | 0.263 / 0.252 | 12.943 / 12.326 | 1.990 / 1.900 |
| 262,144 | 32,768 | 0.262 / 0.254 | 25.557 / 24.308 | 7.989 / 7.584 |

At fixed V=512, growing training from 262k to 2.38m (9.06x) increases iteration
time 12.04x on main and 12.43x on feature; index time grows 8.95x/10.13x.
Coverage changes prevent attributing all of the extra slope to N alone.
Feature iteration runtime ranges from an 8.8% regression at 1m to a 7.1%
improvement at 262k: this experiment supports approximate runtime parity,
not a broad iteration speedup. At the largest N the two-repeat ranges are
available in phases.csv and should accompany comparisons of small differences.

At fixed N=262k, V=2,048 to 32,768 grows 16x, prefix queries grow 18.41x,
and iteration runtime grows 16.69x/15.29x. Initialization grows sharply and
nonlinearly with the selected validation sessions; at V=32k it accounts for
about three quarters of index+initialization+one-iteration time. This is measured
existing initialization work, not evidence that a session is a constant-cost
query. Its exact dominant inner operations were not profiled in this campaign.

## Allocation and memory scaling

Iteration-only allocator measurements; requested GiB are cumulative traffic,
not simultaneous resident memory. Process peak MiB is the maximum of the two
uninstrumented runs and covers all phases.

| N / V | Allocation calls main / feature | Requested GiB main / feature | Extra live heap MiB main / feature | Process peak MiB main / feature |
|---|---:|---:|---:|---:|
| 65k / 512 | 26,816 / 12,071 | 0.380 / 0.290 | 11.3 / 10.9 | 39.1 / 38.3 |
| 262k / 512 | 64,616 / 12,471 | 1.138 / 1.042 | 65.0 / 63.1 | 130.4 / 131.7 |
| 1m / 512 | 559,595 / 13,395 | 4.271 / 4.051 | 268.0 / 236.1 | 514.3 / 501.0 |
| 2.38m / 512 | 785,547 / 13,995 | 9.431 / 9.127 | 661.5 / 426.0 | 969.4 / 1,011.9 |
| 262k / 2k | 233,176 / 42,227 | 4.399 / 4.159 | 51.1 / 73.1 | 148.0 / 117.9 |
| 262k / 8k | 3,385,992 / 208,899 | 18.892 / 16.648 | 51.2 / 57.1 | 171.8 / 154.8 |
| 262k / 32k | 8,863,554 / 741,411 | 72.502 / 66.531 | 47.3 / 43.4 | 126.2 / 158.9 |

At full training size, feature reduces allocator calls by 98.2%, cumulative
requested bytes by only 3.2%, and measured extra live iteration heap by 35.6%.
At V=32k those reductions are 91.6%, 8.2% and 8.1%. Total process working-set
peaks do not consistently improve in this single-iteration experiment. Prior
multi-iteration Yoochoose memory improvements include bounded history, which
is deliberately absent from these iteration-only phases.

At fixed V, resident memory grows strongly with N. At fixed N, cumulative
requested bytes grow with V while measured extra live iteration heap stays in
the tens of MiB. The implementation reduces temporary dense vectors as tasks
finish; it does not retain an N-by-V matrix. Scheduling changes the number of
simultaneously live buffers, so these peak samples establish the distinction
between allocation traffic and residency without establishing a precise memory
growth exponent.

The unchanged dense per-validation-session contribution vectors and reductions
remain a major structural source of allocation traffic. One N-element f64
vector per validation session alone implies 9.06 GiB at full N/V=512 and
64 GiB at N=262k/V=32k, close to feature's measured 9.13 and 66.53 GiB total
iteration requests. This is an allocation-volume attribution from code and
measurements, **not a measured time breakdown or physical bandwidth result**.
Retrieval, prediction, metric evaluation, buffer zeroing and dense reduction
are all inside the iteration timing; profiling is needed to rank their time
costs. Allocator-call elimination by itself has not removed these costs.

## Separate convergence evaluation

The original small history cases remain in raw evidence. Their real iteration
vectors were all zero, so they are excluded from representative convergence
claims. A separate bounded supplement uses nonzero measured contributions at
65,536/32,768 and 262,144/512, replayed with deterministic positive scale factors
from approximately 0.505 to 1.495 for 100 or 1,000 history samples. This retains
real contribution sparsity and signs while varying samples reproducibly.

These are cost fixtures, not independent Monte Carlo histories or evidence of
statistical convergence. Fixture construction is measured separately and
excluded from convergence runtime. The construction algorithms differ and its
time is not a fair comparison of production history-update cost. Each of two
timing processes performs three checks on the same constructed history: six
samples include warm-cache reuse and are not six independent processes.

Supplement measurements and numerical comparisons are in [history/](history/).

Seconds are medians of six checks; process peaks include fixture construction.
The 65k fixtures have 1,950 nonzero contributions; the 262k fixture has 89.

| N | History samples | Check seconds main / feature | Calls per check main / feature | Requested GiB per check main / feature | Process peak MiB main / feature |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 100 | 0.139 / 0.0374 | 134,165 / 1 | 0.347 / 0.000488 | 246.4 / 93.6 |
| 65,536 | 1,000 | 1.513 / 0.0355 | 148,565 / 1 | 2.544 / 0.000488 | 2,088.1 / 93.4 |
| 262,144 | 1,000 | 7.665 / 0.1959 | 543,979 / 1 | 10.176 / 0.001953 | 8,289.6 / 313.4 |

At 65k, increasing history length tenfold increases main's check time 10.9x,
while feature remains approximately constant. At 1,000 samples feature checks
are 42.6x/39.1x faster at 65k/262k on these fixtures. Feature retains at most
100 running means per training session and traverses that window, whereas main
retains and transforms the full history. Both remain sensitive to N; bounded
history removes growth with history length beyond the window, not growth with
training size. Main's per-check extra live requested heap is 153.6/1,503.7 MiB
at 65k with 100/1,000 samples and 6,014.5 MiB at 262k/1,000. Feature uses
0.5/0.5/2.0 MiB, respectively, above the already resident history.

Fixture construction itself is not free: for 262k/1,000 it takes 1.03 seconds
on main versus 27.77 seconds on feature in this harness. Main creates complete
per-session histories in one pass; feature replays every row through its
production `push`. This is why construction is excluded from the check speedup
and cannot establish an end-to-end or production history-update speedup.

## Numerical checks and evidence

All 60 original processes completed. Export validates every finite, dense
session output, the expected N, phase sequence, binary/input hashes, three
cross-revision pairs and four repeat/instrumentation comparisons per case.
The 70 original comparisons pass the established absolute tolerance of 1e-12;
maximum observed absolute difference is **2.168404344971009e-19**. Floating-point
reduction order can differ, so this is numerical equivalence, not bit identity.
Convergence errors are checked separately at the same tolerance. Hashes retain
output identity; full per-session bit files remain in the temporary campaign
and can be regenerated rather than committing large datasets or outputs.

[records.json](records.json) contains per-process phases, memory counters,
commands and output hashes. [comparisons.json](comparisons.json) records all
paired and repeat/instrumentation comparisons. [logs.json.gz](logs.json.gz)
retains stdout/stderr, including convergence scalars. CSV is derived from these
records by the checked exporter; it includes min/max runtime, both memory
counters and allocation metrics for every phase.

The supplement completes all 18 processes and 21 comparisons; maximum absolute
contribution difference is 5.421010862427522e-20 and maximum convergence-scalar
difference is 3.885780586188048e-16. The maximum contribution ULP distance is
38 in the original campaign and 9 in the supplement, occurring at small values.
All 91 retained output comparisons pass. The original campaign takes 471.25
seconds and the supplement 360.69 seconds: **13 minutes 52 seconds combined**,
including process startup, output writing and between-run numerical checks.
An initial supplemental attempt was stopped after three completed processes
and part of a fourth because export validation overlapped it. Those timings
are excluded; its raw files remain in the task temporary directory. Including
that discarded attempt, benchmark execution stays below 15 minutes. Final
validation/export and library testing run after the retained measurements.

## Measured costs versus projections

A simple iteration-only extrapolation at full N/V=512 gives about 165/158
seconds for 100 iterations and 27.5/26.4 minutes for 1,000 (main/feature).
At N=262k/V=32k it gives about 13.3/12.6 minutes for 100 and 2.22/2.11 hours
for 1,000. **These are arithmetic projections, not measured full computations.**
They omit history updates, convergence checks, final aggregation and changes in
retrieval work across permutations; add initialization/index only once.
The production feature loop also reuses some buffers included in this public
single-call benchmark. Neither stopping iteration count nor full-run speedup
can be inferred from this experiment.

The actionable bottlenecks are the dense O(N*V) requested allocation traffic,
large-validation initialization, and retained-history/convergence scaling on
main. Further optimization needs phase profiling and equivalent-output checks;
the measurements do not justify changing scientific stopping rules or summation
order. Natural-session diversity and another host remain useful follow-ups.

## Reproduction

Use a fresh root and the same source files, a Windows collector, cached pinned
dependencies and the recorded compiler. From repository root in PowerShell:

```powershell
$campaignRoot = Join-Path $env:TEMP 'illoominate-scalability-reproduction'
$pythonBase = python -c "import sys; print(sys.base_prefix)"
$env:PATH = "$pythonBase;$env:PATH" # PyO3's Python DLL directory
python benches/run_scalability.py prepare $campaignRoot --source D:\git\serenade\target\scaled-local-100x-10x-items
python benches/run_scalability.py build $campaignRoot --target D:\git\illoominate\target --main 2def10fd60f8e877d9ba406cb6c07386d1a53e26 --feature 693acdbcfaa9a3aec18d628c3f0eeb933d794f9f
python benches/run_scalability.py run $campaignRoot --budget 1500
python benches/run_scalability.py run $campaignRoot --budget 600 --history-only
# Capture machine, power plan, affinity and timestamp as hardware.json in each campaign folder.
# Run validation/export after measurements, to avoid collector contention.
python benches/summarize_scalability.py "$campaignRoot/campaign-scaled" "$campaignRoot/results"
python benches/summarize_scalability.py "$campaignRoot/campaign-history" "$campaignRoot/history-results"
python -m unittest discover -s benches -p 'test_*.py'
```

Each child has a maximum 180-second timeout, further limited by remaining
campaign budget, and is terminated on timeout. Runs are serial. Completed raw
records survive a failure; directories refuse accidental overwrite. A complete
campaign must fit its budget for export to succeed. Compilation, preparation,
validation/export and documentation are outside benchmark runtime. Source data,
prior evidence and the repository lockfile are preserved.

Verification: all 10 Python benchmark tests pass. All 53 feature library tests
pass in the pinned release build with `cargo test --release --offline --locked
--manifest-path "$campaignRoot/builds/feature/Cargo.toml" --lib --
--test-threads=1` (using the Python DLL PATH setup above and the recorded target
directory). An initial parallel library run passed 52 tests and failed one
configuration test: these tests set and assert the process-global logging level
concurrently. The serial run avoids that existing shared-state race. Existing
compiler warnings remain; no production code was changed for this campaign.
