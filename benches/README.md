# Scalability benchmarks

This directory retains the final cumulative OTTO iteration and synthetic history
benchmarks. Both use identical workloads and pinned dependencies across revisions,
with separate release binaries for timing and allocation counting. Existing
Criterion Shapley and LOO sources remain as commented historical scaffolding
(they have no executable `main`). The integration manifest
is [INTEGRATION.md](INTEGRATION.md).

## Structural complexity

Let N be training sessions, V validation sessions, M Monte Carlo iterations,
P workers and W=min(M,100). Main allocated/reduced one dense N-vector per
validation session and rebuilt cumulative history matrices at convergence checks.
The integration uses at most min(P,V) dense accumulators, an atomic session
scheduler and a contiguous W-row running-mean ring.

| Bookkeeping operation | Main | Integration |
| --- | --- | --- |
| Per-iteration dense zeroing/reduction | O(VN) work/allocation traffic | O(min(P,V)N) |
| Retained numeric history | O(NM) | O(NW) |
| One convergence check | O(NM) work and matrix scratch | O(NW) work, no history-sized scratch |
| Session sequence preparation, length L | O(L²) copied/retained elements | O(L), grow prefix and borrow full suffix |

With bounded P, W, session lengths, neighborhoods and per-query recommendation
cost, total iterative time falls from **O(MVN + NM²) to O(M(V + N))** and
auxiliary space from **O(NM) to O(N)**. The space claim also assumes V=O(N):
collected validation keys otherwise contribute O(V). Convergence checks occur at
bounded intervals; input/index storage is excluded. The 100-row bound is constant in M,
not N. The original O(VN) allocation traffic does not mean all V vectors were
resident simultaneously. Retrieval and recommendation can exceed the bounded
query assumption. Sequence preparation bounds do not describe complete evaluation.
Owned Dataset APIs and allocating compatibility defaults remain available.

Build these cross-revision harnesses with build_efficiency.py below. It sets
`cumulative_feature` only for revisions containing bounded history. Direct
`cargo bench` without that cfg selects baseline compatibility paths in these
two harnesses and is unsuitable for measuring the optimized history/preparation.

## Measured evidence and limits

The retained [OTTO phase table](evidence/otto/phases.csv),
[history phase table](evidence/history/phases.csv) and
[host description](evidence/hardware.json) come unchanged from `4aa2017`'s final
cumulative campaign. Main was `2def10fd60f8e877d9ba406cb6c07386d1a53e26`;
optimized production was `2b93123dc57829cf392a402cd4245e7745925736`, identical to
`4aa2017` and this integration's production source. No production correction was
introduced during curation.

At N=1,048,576/V=128, one Monte Carlo iteration took median **0.358 / 0.121 s**
(main / optimized), approximately **2.97× faster**. Requested allocation bytes
fell **2,720,635,264 / 79,223,824**, a **97.1% reduction**; allocation calls fell
187,592 / 3,140. Whole-process peak working set stayed approximately
1.021 / 1.020 GiB: loading and index storage dominate this single-iteration run.
Eight OTTO cases showed iteration ratios of 1.14–2.97×. Initialization showed no
consistent runtime gain and was 7.8% slower in the million-session case.

The history fixture cycles 101 deterministic signed, nonzero rows. At
N=262,144/M=1,000, all history updates took 16.683 / 1.571 s and **three checks
of the completed history together** took 21.956 / 0.0355 s. These synthetic
histories are not a measured OTTO convergence trajectory.

Each case used two uninstrumented timing runs in opposite revision order and one
separate allocation run per revision. Host: Windows 11, i9-10900KF, 64 GiB,
four Rayon workers, Balanced power plan, default affinity, Rust 1.100/MSVC,
Python 3.11, release defaults, no CPU-specific RUSTFLAGS. OTTO used VMIS m=500,
k=50, r=1, MRR@21, alpha=0.8, seed 42, iteration 1. Initialization retains all
100 random-score passes. Loading, preparation, indexing, initialization and
iteration are separate phases; preparation is also done within iteration, so
summing the diagnostic preparation phase would double-count it.

Requested bytes include full new requests on realloc and are allocation traffic,
not physical RAM. Peak extra live heap excludes allocator overhead and starts at
phase entry; process high-water counters include all phases, inputs and outputs.
Instrumented elapsed times are excluded from runtime ratios. Two repeats on one
host give neither confidence intervals nor universal speedups. No full run to
convergence was measured; **these phase ratios are not end-to-end Shapley speedups**.

The original 72 runs yielded 84 full-vector comparisons passing absolute tolerance
1e-12, 60 bit-for-bit. OTTO maximum absolute difference was 3.47e-18; history mean
vectors were all bitwise equal and convergence differed by at most 2.08e-15.
Parallel grouping can change rounding, especially relative convergence near zero.
These fixtures do not prove identical stopping iterations for every dataset.

## Data and historical record

Use existing prepared datasets whenever their hashes match. Raw datasets and all
new outputs belong outside Git. The OTTO source is `otto-recsys-train.jsonl`;
the competition test file is unused. `prepare_otto.py` keeps only clicks, preserves
duplicates and whole sessions, sorts events by timestamp/original position and
sessions by last timestamp/original ID, excludes sessions crossing the
2022-08-28 UTC split and sessions with fewer than two clicks. No item remapping
or length truncation occurs. `prepare_otto_cohorts.py` selects the latest 1,048,576
training sessions, earliest 2,048 validation sessions and earliest 64 sessions
in each length band 2–5, 16–32, 64–128. Historical catalog cohorts are also
produced to keep preparation/manifests reproducible, though not benchmarked here.
Each non-final prefix targets the **complete remaining suffix**. Benchmark
adapters fix dense key order and recency ranks for matched seeded permutations;
production HashMaps remain randomized.

The complete record remains on `feature/hardware-agnostic-performance` at
`4aa2017` (use `git rev-parse 4aa2017` for its full object ID). Inspect any artifact
without checking out or modifying that branch:

```powershell
git show 4aa2017:benches/cumulative-results/README.md
git show 4aa2017:benches/cumulative-results/otto/campaign.json
git show 4aa2017:benches/cumulative-results/history/campaign.json
git show 4aa2017:benches/efficiency-results/data-manifest.json
git show 4aa2017:benches/efficiency-results/cohorts-manifest.json
```

These manifests contain exact source/cohort hashes, configurations and build
identities; campaign directories include comparisons, raw logs and measurement
records. Earlier `yoochoose-results`, `yoochoose-large-results`,
`scalability-results`, `efficiency-results` and `validation-results` remain at
the same revision. Their differing baselines must not be pooled with final results.
To extract a complete directory losslessly outside Git, use `git archive -o`
followed by `Expand-Archive`; avoid shell text redirection for binary artifacts.

Only if preparation is needed (large disk/time cost, outside the smoke budget):

```powershell
python benches/prepare_otto.py D:/data/otto-de_recsys-dataset/otto-recsys-train.jsonl "$task/data"
python benches/prepare_otto_cohorts.py "$task/data" "$task/cohorts"
```

## Reproduce

Run from the repository root with Git, Rust/MSVC, Python 3.11 and cached Cargo
dependencies. The collector uses Windows process high-water APIs. There are no
new Python dependencies. Set `$cohorts` to the existing prepared cohort directory
and use a new `$task` directory. Do not run Python with `-O`: validation uses
assertions. Do not run builds/tests concurrently with timing measurements.

```powershell
$task = Join-Path $env:TEMP 'illoominate-scalability-repeat'
New-Item -ItemType Directory $task | Out-Null
$cohorts = 'PATH/TO/EXISTING/COHORTS'
$pythonBase = python -c "import sys; print(sys.base_prefix)"
$env:PATH = "$pythonBase;$env:PATH"
python benches/build_efficiency.py "$task/builds" main --revision 2def10fd60f8e877d9ba406cb6c07386d1a53e26 --harness benchmark_cumulative.rs --target "$task/target"
python benches/build_efficiency.py "$task/builds" integration --revision working --harness benchmark_cumulative.rs --target "$task/target"
python benches/build_efficiency.py "$task/history-builds" main --revision 2def10fd60f8e877d9ba406cb6c07386d1a53e26 --harness benchmark_cumulative_history.rs --target "$task/target"
python benches/build_efficiency.py "$task/history-builds" integration --revision working --harness benchmark_cumulative_history.rs --target "$task/target"
python benches/make_matrix.py otto "$task/otto-matrix.json" --cohorts $cohorts --smoke
python benches/make_matrix.py history "$task/history-matrix.json" --smoke
python benches/run_efficiency.py "$task/builds" "$task/otto-matrix.json" "$task/otto-runs" --budget 120
python benches/run_efficiency.py "$task/history-builds" "$task/history-matrix.json" "$task/history-runs" --budget 120
python benches/summarize_efficiency.py "$task/otto-runs" "$task/otto-export"
python benches/summarize_efficiency.py "$task/history-runs" "$task/history-export"
python -m unittest discover -s benches -p 'test_*.py'
$env:CARGO_TARGET_DIR = "$task/target"
cargo test --release --offline --locked --manifest-path "$task/builds/integration/Cargo.toml" --lib
```

Use `--revision HEAD` instead of `working` for an immutable committed integration
build; use `--revision 4aa2017` and `--labels feature integration` for a matched
feature comparison. Omit `--smoke` for the original eight OTTO and four history
cases. Keep budgets within the intended execution limit (default 900 seconds per
runner, each child capped at 120 seconds); campaign budgets exclude hashing,
builds, preparation, tests and exports. Run the small smoke first. Full matrices
are for deliberate measurement, not every change.

Build metadata records revision, working-snapshot flag, source/harness/manifest/
lock/binary hashes and compiler. Runner records exact commands, hashes and raw
outputs. The exporter independently checks complete phase schemas, full output
vectors, convergence results, repeat/instrumentation consistency and tolerance
before creating a summary. Full vectors stay outside Git and are reproducible.
The fixed matrices separate training size, validation size and session length.

## Build reproducibility limitations

At the historical baseline and curated integration revisions, root Cargo.lock
failed locked resolution on Cargo/Rust 1.100, and ethnum 1.5.0 failed compilation.
The `82cb2ad` main revision includes the separate build-reproducibility
corrections: its root lock records package version 1.0.0 and ethnum 1.5.3.
The isolated helper uses the frozen [1.0.0 benchmark manifest](Cargo.toml)
from that revision and the separate [benchmark lock](Cargo.lock), including ethnum
1.5.3, for **both** revisions. Its SHA-256 is
`6fa78b2c8c7dc1af429cd649e0d422b48de39ed474682d868b80593358c5e615`.
It cleans only the Illoominate package in the selected target directory before
building, preventing stale revision artifacts. It never updates production
manifests or lockfiles. Offline reproduction requires this resolution's cached
crates; the Python base directory must be on PATH for the linked Python DLL.

Historical benchmark validation used that separate resolution; it does not
establish root-build or wheel validation for later revisions. Minimum toolchain
and other-platform support remain outside that evidence. Whole-tree format
checking also exposes existing formatting in `src/nbr/tifuknn/mod.rs`; scoped
changed-source checks avoid unrelated formatting edits. Dense session IDs remain
an inherited requirement. Python tooling tests cover benchmark tooling, not a
Python wheel integration suite.


## Dependency modernization

The 1.1.0 root dependency graph is intentionally separate from this historical
resolution. Run the historical helper from the documented historical revisions
when reproducing the original claims; its `--revision` selects source only,
not a modern dependency matrix. Do not use it to validate 1.1.0 dependencies.
See the [1.1.0 migration and validation report](../docs/dependency-modernization-1.1.0.md)
for root-lockfile checks and the bounded regression comparison.
