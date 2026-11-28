# Integration manifest

Integration is based directly on main `2def10fd60f8e877d9ba406cb6c07386d1a53e26`.
The complete audited feature delta ends at `4aa2017`; its production implementation
is identical to `2b93123dc57829cf392a402cd4245e7745925736`. The original feature branch
is the immutable engineering and scientific archive. No whole-branch merge is used.

All 19 changed production files are retained byte-for-byte after newline
normalization, including their correctness tests. Public owned-vector APIs remain,
with default compatibility implementations for new borrowed/workspace methods.
The Python wrapper and dependency declarations are unchanged. No scientific
parameters, recommendation rules, RNG sampling, stopping rules or metrics are altered.

Only final cumulative OTTO and bounded-history harnesses are added to the existing
Criterion suite. Shared hashing, numerical checks and Windows process measurement
replace duplicate pipeline imports. OTTO preparation and its deterministic cohort
selection remain intact. Matrices are portable templates; make_matrix.py generates
local paths outside Git. The runner defaults to a 900-second budget. Benchmark
support Rust changes only in formatting. Final phase summaries and hardware metadata
are retained; detailed logs and every intermediate campaign stay on the feature branch.

New consolidation files are benchmark_support.py, test_benchmark_support.py,
make_matrix.py, otto-matrix.json, history-matrix.json and this manifest. The pinned
benchmark lock and final evidence are relocated without content changes.
No changed file was classified as unrelated. Raw datasets are never integrated.

## Cumulative file audit

Categories are primary purpose: production rows also retain embedded correctness
coverage. Excluded scientific tests belong to superseded benchmark pipelines;
the historical suite remains runnable on its original revision.

Counts: Benchmark infrastructure: 11, Essential documentation: 2, Historical experimental evidence: 92, Production implementation: 19, Redundant development artifact: 20, Scientific regression test: 5.

| Feature-delta path | Classification | Integration decision |
| --- | --- | --- |
| `Cargo.toml` | Benchmark infrastructure | Retain only two final harness registrations; dependencies unchanged. |
| `README.md` | Essential documentation | Consolidate scalability explanation and reproduction instructions. |
| `benches/README.md` | Essential documentation | Consolidate scalability explanation and reproduction instructions. |
| `benches/benchmark_convergence.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_cumulative.rs` | Benchmark infrastructure | Retain final harness/preparation/build/run/export; share common utilities. |
| `benches/benchmark_cumulative_history.rs` | Benchmark infrastructure | Retain final harness/preparation/build/run/export; share common utilities. |
| `benches/benchmark_history_updates.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_kmc_end_to_end.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_loo_workspace.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_mc_history.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_otto.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_random.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_scalability.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_session_dataset.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_validation.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/benchmark_yoochoose.rs` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/build_efficiency.py` | Benchmark infrastructure | Retain final harness/preparation/build/run/export; share common utilities. |
| `benches/cumulative-results/README.md` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/hardware.json` | Historical experimental evidence | Retain final summary under benches/evidence; full records remain on feature. |
| `benches/cumulative-results/history/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/history/comparisons.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/history/elapsed.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/history/phases.csv` | Historical experimental evidence | Retain final summary under benches/evidence; full records remain on feature. |
| `benches/cumulative-results/history/raw-logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/history/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/otto/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/otto/comparisons.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/otto/elapsed.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/otto/phases.csv` | Historical experimental evidence | Retain final summary under benches/evidence; full records remain on feature. |
| `benches/cumulative-results/otto/raw-logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/cumulative-results/otto/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/README.md` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/cohorts-manifest.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/data-manifest.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/failed-history-probe.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/hardware.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/history/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/history/comparisons.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/history/elapsed.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/history/phases.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/history/raw-logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/history/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/otto/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/otto/comparisons.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/otto/elapsed.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/otto/phases.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/otto/raw-logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/efficiency-results/otto/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/prepare_otto.py` | Benchmark infrastructure | Retain final harness/preparation/build/run/export; share common utilities. |
| `benches/prepare_otto_cohorts.py` | Benchmark infrastructure | Retain final harness/preparation/build/run/export; share common utilities. |
| `benches/prepare_yoochoose.py` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/prepare_yoochoose_builds.py` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/prepare_yoochoose_full.py` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/profile_yoochoose.py` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/run_efficiency.py` | Benchmark infrastructure | Retain final harness/preparation/build/run/export; share common utilities. |
| `benches/run_scalability.py` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/run_yoochoose.py` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/run_yoochoose_large.py` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/scalability-results/README.md` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/comparisons.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/elapsed.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/hardware.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/history/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/history/comparisons.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/history/elapsed.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/history/hardware.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/history/logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/history/phases.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/history/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/phases.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability-results/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/scalability_support.rs` | Benchmark infrastructure | Retain final harness/preparation/build/run/export; share common utilities. |
| `benches/summarize_efficiency.py` | Benchmark infrastructure | Retain final harness/preparation/build/run/export; share common utilities. |
| `benches/summarize_scalability.py` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/summarize_yoochoose_large.py` | Redundant development artifact | Exclude superseded harness/pipeline; final cumulative suite covers principal claims. |
| `benches/test_efficiency.py` | Scientific regression test | Retain relevant tooling regression coverage. |
| `benches/test_otto.py` | Scientific regression test | Retain relevant tooling regression coverage. |
| `benches/test_scalability.py` | Scientific regression test | Exclude superseded pipeline fixtures; consolidate timeout/numerical rejection tests. |
| `benches/test_yoochoose_export.py` | Scientific regression test | Exclude superseded pipeline fixtures; consolidate timeout/numerical rejection tests. |
| `benches/test_yoochoose_full.py` | Scientific regression test | Exclude superseded pipeline fixtures; consolidate timeout/numerical rejection tests. |
| `benches/validation-results/README.md` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/initialization/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/initialization/comparisons.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/initialization/elapsed.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/initialization/phases.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/initialization/raw-logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/initialization/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/lazy/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/lazy/comparisons.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/lazy/elapsed.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/lazy/phases.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/lazy/raw-logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/lazy/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/preparation.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/random-preparation.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/scheduling/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/scheduling/comparisons.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/scheduling/elapsed.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/scheduling/phases.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/scheduling/raw-logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/validation-results/scheduling/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/README.md` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/allocation-table.md` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/campaign.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/coverage.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/equivalence.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/export.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/hardware.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/incomplete-logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/logs.json.gz` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/matrix.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/records.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/repeatability.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/results.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/summary.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-large-results/table.md` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/.gitattributes` | Benchmark infrastructure | Relocate to benches/.gitattributes; preserve exact lockfile bytes on Windows. |
| `benches/yoochoose-results/Cargo.lock` | Benchmark infrastructure | Relocate unchanged to benches/Cargo.lock; isolated benchmark resolution only. |
| `benches/yoochoose-results/build-manifest.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/data-manifest.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/equivalence-alloc.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/equivalence-profile.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/equivalence-time.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/output-sha256.json` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/phases.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/repeatability-time.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/results-alloc.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `benches/yoochoose-results/results-time.csv` | Historical experimental evidence | Exclude; immutable feature revision preserves complete evidence. |
| `src/importance/candidate_neighbors.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/importance/k_loo.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/importance/k_mc_shapley.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/importance/mc_history.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/importance/mc_utils.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/importance/mod.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/f1metric.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/hitrate.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/mod.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/mrr.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/ndcg.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/precision.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/recall.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/st.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/sustainable_mrr.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/metrics/sustainable_ndcg.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/sessrec/types.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/sessrec/vmisknn/mod.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |
| `src/sessrec/vmisknn/topk.rs` | Production implementation | Retain verbatim; embedded scientific regression tests included. |

## Historical curated-branch verification (2026-11-28)

This section records validation of `b2ceddc` before its merge into main. Main
also receives the separate build-reproducibility branch first, correcting the
root lock and serializing tests that modify global logging. Statements below
about the root-build blocker describe the curated branch at that time.

- All 56 production source files match committed feature `4aa2017` after newline
  normalization; `git diff 4aa2017 -- src` is empty. The 19 changed source files
  are the complete production delta. Root dependencies, Cargo.lock, Python
  wrapper and packaging declarations are unchanged from main.
- Isolated pinned release testing passed all 54 library tests, all binary test
  targets (zero tests) and one doctest. Two additional temporary external API
  probes compiled original Metric/Dataset implementations and checked borrowed
  defaults and object safety; retained tests exercise original retrieval-model
  implementations, seeded permutations, early stopping and multiple worker counts.
- All eight retained Python tooling tests passed. All 16 historical Python
  tooling tests also passed in an extracted feature snapshot outside the checkout.
- A temporary history mutation (window 100 to 99) was rejected by the independent
  history oracle; restoring the source made that test pass. No mutation entered Git.
- Two OTTO and two synthetic-history smoke campaigns compared main/integration
  and feature/integration, with opposite-order timing repeats and allocation runs:
  24 child runs, 28 full-vector comparisons, all bitwise equal. Convergence max
  absolute difference was 2.43e-17, below 1e-12. OTTO used 2,048 training/eight
  validation sessions/four workers; history used 128 sessions/101 updates/three
  checks. Measured campaign time was approximately 12 seconds in total, well
  within the additional benchmark budget. These are smoke checks, not new speedup
  measurements. The large campaign's 84 comparisons remain applicable because
  the production source and benchmark computation are preserved.
- Fresh isolated integration builds exercised both retained harnesses in timing
  and allocation modes. A fresh archived-main OTTO build also passed using the
  curated helper and pinned lock. Full portable matrices reproduce all original
  eight OTTO and four history configurations; preparation fixture tests and CLI
  help, runner, independent exporter and source/binary hash checks passed.
- Scoped rustfmt checks pass for all changed Rust files and retained harnesses;
  Git whitespace checks pass. Whole-tree rustfmt still finds pre-existing
  formatting in src/nbr/tifuknn/mod.rs. Existing compiler warnings are preserved,
  including redundant borrows in the original contribution evaluation.

Review found no required scientific or production changes beyond the validated
feature implementation. Workspace ownership remains per parallel task; relaxed
atomic scheduling only assigns unique sessions and Rayon joins before reduction.
Bounded history retains separate convergence/final summation behavior, including
signed zero; allocation-compatible defaults preserve existing model/metric APIs.
Public compatibility methods and independent test oracles are intentional retained
code. Bench-only dual-revision cfg flags are documented, not production options.

The root locked build remains blocked by existing lock resolution on installed
Rust/Cargo 1.100; historical ethnum 1.5.0 compilation limitations are unchanged.
Successful tests/builds use the separate historical benchmark lock (ethnum 1.5.3)
for matched revisions, not a claim that the root lock now builds. Wheel packaging,
minimum toolchain and other operating systems were not verified. See README.md
in this directory for exact reproduction, dependency and measurement limitations.

Raw outputs, build snapshots, API probes and mutation logs live in the task-owned
OS temporary directory, not this branch. Existing Yoochoose and prepared OTTO
inputs were reused without modification. The original checkout's uncommitted
source and lock changes were deliberately excluded. No push or merge is performed.
