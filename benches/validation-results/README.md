# Validation and initialization overhead

## Random-score initialization

The follow-up to `2956196` captures each session length once instead of cloning
its items in each of 100 passes. Each pass converts a shuffled session once and
borrows its target suffixes. Target preparation changes from O(100 sum L^2)
item writes to O(100 sum L), with O(Lmax) reusable scored scratch per active
pass and an O(V) length lookup. The existing shuffled item and key buffers,
100 passes, seeds, key-then-item shuffle order, recommendation count and metric
arithmetic are preserved. Bagging also uses the borrowed validation visitor.

OTTO initialization seconds (median of two runs, before -> after):

| Case | Seconds | Allocations before -> after | Requested bytes before -> after |
|---|---:|---:|---:|
| N=65,536, V=128, P=4 | 0.321897 -> 0.319935 | 330,901 -> 318,108 | 3,469,698,828 -> 3,469,535,740 |
| N=1,048,576, V=128, P=4 | 0.698328 -> 0.741850 | 337,001 -> 324,208 | 4,553,639,052 -> 4,553,475,964 |
| N=262,144, V=512, P=4 | 3.137632 -> 3.100957 | 1,841,453 -> 1,790,243 | 25,275,434,616 -> 25,274,583,464 |
| Long sessions, V=64, P=4 | 14.823364 -> 14.837648 | 5,970,518 -> 5,964,119 | 98,511,562,744 -> 98,509,382,872 |
| Catalog=262,144, P=4 | 0.020732 -> 0.020830 | 204,209 -> 191,416 | 945,079,196 -> 944,916,108 |
| N=65,536, V=128, P=1 | 1.278233 -> 1.225074 | 330,901 -> 318,108 | 3,469,698,828 -> 3,469,535,740 |

This removes avoidable copying, but does not establish an end-to-end speedup:
the million-session case regresses 6.2%, and the long-session case is flat.
Retrieval/prediction allocations dominate the requested bytes. Requested bytes
measure allocations, not repeated writes into retained capacity. Initialization
peak extra live bytes vary in both directions (see `initialization/phases.csv`);
whole-process peaks include loading/index construction and cannot isolate this
small change. The 36 runs consumed 252.281 measured process seconds.

`benchmark_random.rs` isolates preparation with an empty retrieval/prediction
model, retaining all 100 seeded passes and MRR evaluation. It is a structural
microbenchmark, not a recommender throughput claim. `random-preparation.json`
contains all outputs and build hashes. Median seconds and allocation bytes:

| Length / sessions / workers | Seconds before -> after | Speedup | Bytes before -> after |
|---|---:|---:|---:|
| 64 / 8 / 1 | 0.001357 -> 0.000601 | 2.26x | 721,120 -> 518,208 |
| 256 / 8 / 4 | 0.003854 -> 0.000747 | 5.16x | 2,905,024 -> 2,087,712 |
| 1024 / 1 / 1 | 0.025286 -> 0.001177 | 21.48x | 5,738,208 -> 5,330,292 |
| 4096 / 1 / 4 | 0.104685 -> 0.005068 | 20.65x | 22,986,192 -> 21,349,476 |

Peak extra live bytes for length 4096 fell from 676,408 to 578,252; scheduling
makes parallel peaks variable. Two timing runs alternate revision order; one
allocation run follows. Reproduce by building the harness with the existing
build helper at `2956196` and the initialization commit, then invoking time and
alloc executables with each three-number row above. Use the same pinned lock
and Python DLL PATH setup documented below. OTTO uses the same six cases as
`lazy/campaign.json`; labels `lazy-final` and `initialized-final` identify the
snapshots in `initialization/campaign.json`. The former has the runtime code
of `2956196`; metadata identifies its earlier object-safety correction timing.

All 42 full-vector comparisons (revisions, repeats and instrumentation) are
bit-for-bit identical. The expanded Rust fixture compares both random and
bagging mean/stddev bit patterns against the original implementations for all
nine metrics at one and four workers, including empty, singleton, repeated-item
and unequal-length sessions. All 54 library tests pass. A captured seeded MRR
result remains an additional independent oracle. Original routines are retained
only under cfg(test). No statistical workload was reduced.

An unmeasured draft converted the entire flattened corpus to scored items;
it was discarded because it added corpus-sized scratch when session-local
conversion suffices. Existing retrieval/prediction allocations and metric suffix
scans remain the main initialization bottlenecks. Legacy owned API callers,
including KLOO and public score-session helpers, still materialize owned queries.

Independent follow-up to `e37a82c` on `feature/hardware-agnostic-performance`.
Previous [OTTO/history evidence](../efficiency-results/README.md) and Yoochoose
results remain unchanged. Raw datasets remain outside Git.

## Lazy validation sequences

SessionDataset now converts a session to scored items once, grows one reusable
prefix, and borrows its chronological suffix. Preparation changes from O(L?)
copied items and live storage to O(L) for session length L. All L?1 queries are
still evaluated. Existing owned DatasetEntry APIs remain available; external
Dataset implementations use the original default path. The visitor requires
Self: Sized so Dataset remains object safe. Metric slice methods have compatible
allocating defaults; all nine built-in metrics consume borrowed targets without
changing their arithmetic. KMC uses the visitor; dense batching is unchanged.
No retrieval caches or dependency changes were introduced.

Preparation-only measurements (median of two uninstrumented runs; fixed owned
then lazy order, useful for complexity rather than broad speedup claims):

| L | Repeats | Owned / lazy total ms | Requested bytes owned / lazy | Allocations owned / lazy | Peak extra live bytes owned / lazy |
|---:|---:|---:|---:|---:|---:|
|64|2048|77.747 / 0.782|144,310,272 / 4,161,536|268,288 / 4,096|67,584 / 2,032|
|256|128|34.953 / 0.116|136,814,592 / 1,046,528|66,176 / 256|1,056,768 / 8,176|
|1024|8|64.898 / 0.034|134,871,552 / 262,016|16,440 / 16|16,809,984 / 32,752|
|4096|1|120.125 / 0.059|268,762,944 / 131,056|8,201 / 2|268,566,528 / 131,056|

`preparation.json` includes raw output, build/source/binary hashes and compiler
metadata. This isolates materialization, excludes retrieval/metrics, and checks
equal query/target lengths and boundary-item observations through black_box.
The regression test independently compares every prefix and suffix including
repeats, narrowing u64 IDs, empty/singleton/missing sessions. A deliberate suffix
start mutation pos?1 failed that test; the mutation was restored.

End-to-end phase results on prepared temporal click-only OTTO:

| Case (N / validation sessions / workers) | Iteration seconds before / after | Ratio before/after | Requested bytes before / after | Allocations before / after |
|---|---:|---:|---:|---:|
|65,536 / 128 / 4|0.040791 / 0.044371|0.92?|30,991,552 / 30,941,984|3,207 / 2,717|
|1,048,576 / 128 / 4|0.147714 / 0.144945|1.02?|179,936,688 / 179,887,120|3,642 / 3,152|
|262,144 / 512 / 4|0.826416 / 0.748483|1.10?|167,333,544 / 166,949,864|15,621 / 12,719|
|long sessions: 65,536 / 64 / 4|1.971398 / 1.891350|1.04?|71,273,288 / 63,053,928|21,048 / 9,993|
|262,144-item catalog: 32,768 / 128 / 4|0.001246 / 0.001352|0.92?|15,047,040 / 14,997,472|2,156 / 1,666|
|65,536 / 128 / 1|0.138982 / 0.138808|1.00?|24,700,096 / 24,650,528|3,195 / 2,705|

Two timing runs in opposite revision order and one allocation run per case,
36 subprocesses, 253.7 seconds execution. Both revisions perform the original
100-pass initialization. Load/index/initialization phases are controls; only
iteration preparation changes here. Long-session requested bytes fell 11.5%,
allocations 52.5%. Short cases regress 8?9%; no universal timing improvement is
claimed. Some peak live measurements increase because concurrent dense batches
overlap differently; the worker-bounded O(PN) accumulator remains unchanged.
Process peaks include loading/index construction and do not isolate iteration
memory. Exact phase/process values are in `lazy/phases.csv`.

All 42 complete contribution-vector comparisons (between revisions, repeatability,
and instrumentation) were bit-for-bit equal, including the million-session case.
`lazy/comparisons.json` records unequal counts, max absolute error and ULP distance;
`lazy/raw-logs.json.gz`, records and campaign metadata retain reproducibility data.
The measured snapshot predates only the visitor Self: Sized API correction and
its dyn Dataset compile test; the corrected source was separately rebuilt for
preparation measurements and all 54 Rust library tests passed. Fifteen Python
benchmark infrastructure tests passed. No Python API implementation changed.

## Reproduction and limitations

Reuse the prepared cohorts described in the earlier OTTO documentation, with
hashes/case arguments in `lazy/campaign.json`. No download or preprocessing is
needed when those files are present. On Windows put the Python installation
base directory on PATH for the PyO3 DLL. Build isolated snapshots with:

```powershell
python benches/build_efficiency.py $env:TEMP/validation-builds before --revision e37a82c --harness benchmark_otto.rs --target D:/git/illoominate/target
python benches/build_efficiency.py $env:TEMP/validation-builds after --harness benchmark_otto.rs --target D:/git/illoominate/target
python benches/run_efficiency.py $env:TEMP/validation-builds matrix.json $env:TEMP/validation-runs --budget 600
python benches/summarize_efficiency.py $env:TEMP/validation-runs results
python benches/build_efficiency.py $env:TEMP/validation-builds preparation --harness benchmark_validation.rs --target D:/git/illoominate/target
```

Use case definitions from campaign.json for matrix.json (paths can be relocated;
verify SHA256). The before adapter must retain its original owned behavior;
the after OrderedDataset forwards the new visitor. The build helper emits
hashed executable filenames on this compiler; select time-*.exe and alloc-*.exe.
Run preparation executables with `64 2048`, `256 128`, `1024 8`, `4096 1`.

Both revisions use the existing pinned `benches/yoochoose-results/Cargo.lock`
(SHA256 6fa78b2c8c7dc1af429cd649e0d422b48de39ed474682d868b80593358c5e615).
Rust 1.100 requires its ethnum 1.5.3 workaround instead of root lock ethnum 1.5.0.
Root Cargo.toml/Cargo.lock were not modified. Builds use release, offline, locked,
the same compiler/environment and shared dependency target. No CPU-specific flags.
These are short shared-desktop observations, not confidence intervals or hardware
universality claims. Actual query counts, catalog sizes and input hashes are
recorded in raw outputs/campaign. The full Cartesian product was not measured.
History/convergence/index algorithms are unchanged and not rebenchmarked here.
Retrieval/scoring still dominate long-session runtime; borrowed targets do not
eliminate metric-specific suffix scans or recommendation costs. Public legacy
owned APIs intentionally retain their ownership/copying behavior.
