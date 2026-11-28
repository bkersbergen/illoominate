# Illoominate 1.1.0 dependency modernization

Dependency review date: 2026-11-28. Baseline: `82cb2ad` (1.0.0).
The root manifest and lockfile define the modern build. Historical benchmark
resolution and evidence remain separate and unchanged.

## Direct Rust dependencies

Versions below are the direct dependency's resolved version, not every version
of the same crate present transitively. Cargo also refreshed the transitive graph.

| Dependency | 1.0.0 root lock | 1.1.0 root lock |
| --- | --- | --- |
| csv | 1.3.0 | 1.4.0 |
| dary_heap | 0.3.6 | 0.3.9 |
| itertools | 0.12.0 | 0.15.0 |
| num_cpus | 1.16.0 | 1.17.0 |
| rand | 0.8.5 | **0.8.8, exactly pinned** |
| rayon | 1.10.0 | 1.12.0 |
| indicatif | 0.17.7 | 0.18.6 |
| config | 0.13.4 | 0.15.27 |
| serde | 1.0.193 | 1.0.229 |
| chrono | 0.4.38 | 0.4.45 |
| log | 0.4.21 | 0.4.35 |
| env_logger | 0.10.1 | 0.11.12 |
| sprs | 0.11.2 | 0.11.6 |
| grouping_by | 0.2.2 | 0.2.2 (current) |
| pyo3 | 0.21.2 | **0.29.3** |
| polars | 0.44.2 | 0.55.2 |
| pyo3-polars | 0.18.0 | 0.28.0 |
| approx (dev) | 0.5.1 | 0.5.1 (current) |
| criterion (dev) | 0.5.1 | 0.8.2 |
| average | 0.14.1 | Removed unused direct dependency |
| ndarray-npy | 0.8.1 | Removed unused direct dependency |
| bincode | 1.3.3 | Removed unused direct dependency |
| core_affinity | 0.7.6 | Removed unused direct dependency |
| polars-lazy | 0.44.2 | Removed unused direct dependency |
| polars-core | 0.44.2 | Removed redundant direct dependency |
| pyo3-log | 0.11.0 | Removed unused direct dependency |

Removal was checked against active source references and compilation. Polars
still brings some removed crates transitively; removal is not a claim that the
entire graph no longer contains them. All direct Rust dependencies except the
two explained below use the current compatible stable release at review time.

## Compatibility exceptions and sampling

- **Rand:** latest stable is 0.10.4. Retain exactly 0.8.8 to preserve scientific
  sampling. The [Rand migration guide](https://rust-random.github.io/book/update-0.9.html)
  documents sampling changes across generations. A release-mode probe compared
  StdRng-seeded shuffle, integer-range draws and choose_multiple for 100 seeds
  and lengths 1, 2, 3, 7, 31, 128, 1024 and 65537. Rand 0.8.5 and 0.8.8 produced
  identical output; 0.10.4 differed. The committed golden permutation test guards
  the production shuffle at seed + iteration = 42. Transitive Rand 0.10 is
  independent of Illoominate's direct sampling and may coexist in the lockfile.
- **PyO3:** latest stable is 0.30.1. The current
  [pyo3-polars 0.28 bridge](https://docs.rs/crate/pyo3-polars/0.28.0)
  requires PyO3 0.29 and Polars 0.55. A separate PyO3 0.30 would conflict with
  Python native linking and the bridge's Rust types. Upgrade these together when
  the bridge supports the next generation; do not force a second PyO3 version.
- Python Polars moves from 1.12.0 to 1.44.2, the current 1.x compatible with
  Python >=3.10. Python Polars 2.2.0 requires Python >=3.11. Retain the declared
  Python 3.10 floor. Maturin moves from 1.7.4 to 1.16.0 (build constraint >=1.16,<2).
  Pandas and PyArrow remain at 2.2.3 and 18.0.0; this is not a general Python
  dependency upgrade.

No recommendation, Shapley estimation, metric, convergence or production
parallel scheduling implementation changed. Exact seeded results still require
identical dataset key ordering: the existing randomized HashMap iteration and
Python unique/index mapping do not promise cross-process ordering. Neither the
old nor new release guarantees bitwise equality for arbitrary parallel floating
point reductions. Ordered numerical comparisons isolate those existing sources
of nondeterminism; no new numerical tolerance was introduced into production.

## API migrations and toolchain

- Polars series become columns with `into_column()` instead of constructing the
  removed `Column::Series` variant; `DataFrame::new` receives the row count.
- Test interpreter setup uses `pyo3::Python::initialize()` instead of removed
  `prepare_freethreaded_python()`.
- Python indexing uses `with_row_index()` instead of deprecated `with_row_count()`.
- Public function names and call signatures, Dataset/Metric contracts, compatibility
  defaults and output schemas are retained. Rust consumers exchanging Polars or
  PyO3 types must align their dependency versions with this release; old and new
  crate types are nominally distinct. This is source compatibility for the
  application contracts, not cross-version dependency type or binary ABI compatibility.
- The documented Rust minimum rises from 1.82 to **1.95**, now enforced by
  `package.rust-version`. The resolved graph's `sysinfo 0.39.6` (via Polars utils)
  requires 1.95. Rust 1.95 checks cover library, binaries, tests and both active
  benchmarks. Primary validation uses Rust 1.100.0/MSVC, Windows x86_64, CPython 3.11.
  Other platforms and Python versions were not executed in this task.

## Security review

`cargo audit 0.23.0` used RustSec database revision
`c5279d0b0c9e8b70df666eb6d1edbabcfd1176bd` (updated 2026-11-27).
The audit exits **1**, not a clean advisory result:

- `quick-xml 0.39.4`: [RUSTSEC-2026-0194](https://rustsec.org/advisories/RUSTSEC-2026-0194.html)
  (quadratic attribute checking) and
  [RUSTSEC-2026-0195](https://rustsec.org/advisories/RUSTSEC-2026-0195.html)
  (namespace allocation denial of service). Both require >=0.41.0.
  Polars' optional cloud graph uses `object_store 0.13.2`, which requires
  quick-xml ^0.39.0, so Cargo cannot select the patched major-compatible range.
  `cargo tree --locked --target all -e features -i quick-xml` has no active path
  with this package's enabled features. Do not enable cloud/XML features without
  revisiting this upstream constraint. No advisory suppression or patched fork
  masks the result.
- Maintenance warnings: bincode 2.0.1 (RUSTSEC-2025-0141), chrono 0.4.45
  (RUSTSEC-2026-0543), chrono-tz 0.10.4 (RUSTSEC-2026-0555), humantime 2.4.0
  (RUSTSEC-2026-0542). Chrono is current and used for logging as well as Polars;
  the others remain upstream dependencies. Replacing these across Polars is
  outside a compatible dependency refresh. These maintenance risks remain open.

## Historical reproduction

[Historical benchmark instructions](../benches/README.md),
[integration manifest](../benches/INTEGRATION.md), datasets and all evidence are
retained. `benches/Cargo.lock` and evidence bytes are unchanged. The newly frozen
[benchmark manifest](../benches/Cargo.toml) is exactly the `82cb2ad` root manifest;
`build_efficiency.py` uses it rather than the modern root manifest. Its source
revision selector still selects source, not a dependency matrix. Historical
builds therefore retain 1.0.0 / Polars 0.44.2; locked offline dependency resolution
was checked. Original feature, curated integration and main refs are unchanged.

## Validation results

All commands below use the standard root manifest and root lockfile unless
explicitly identified as historical reproduction. Builds use the release defaults;
no optimization flags or algorithm changes were introduced for these comparisons.

| Check | Result |
| --- | --- |
| `cargo build --locked` and `cargo build --locked --release` | Pass |
| `cargo test --locked -- --test-threads=8` | 55 library tests and 1 doctest pass; binary harnesses pass |
| `cargo test --locked --release -- --test-threads=8` | Same 55 library tests and doctest pass |
| Rust 1.95 locked check of lib, bins, tests and two active benchmarks | Pass |
| Python `unittest discover -s benches -p "test_*.py"` | All 8 retained tooling tests pass |
| `maturin build --release --locked`, wheel reinstall, installed-package smoke | Pass on CPython 3.11; pandas interfaces, file evaluation and invalid-model handling checked |
| Public Python API comparison with installed 1.0.0 | Seven exports and signatures unchanged; LOO and evaluation agree within 1e-12 |
| External Rust compatibility tests | Two tests pass for Dataset/Metric implementations, trait objects and borrowed compatibility defaults |
| TIFU predictions and nine evaluation metrics against 82cb2ad | 101 values identical |
| Seeded random probes against Rand 0.8.5 | 100 seeds, eight sizes; all shuffle/range/subset results identical with 0.8.8 |
| Golden permutation test sensitivity | Deliberately swapping two expected IDs fails; restoring the fixture passes |
| Historical helper build preparation | Frozen manifest resolves with the retained lockfile offline; historical lock/evidence unchanged |
| Changed Rust files: rustfmt check, edition 2021, skip_children=true | Pass |
| `git diff --check` | Pass |

Unmodified baseline quality limitations remain visible. Plain `cargo clippy
--locked --lib --bins --tests --bench benchmark_cumulative --bench
benchmark_cumulative_history` rejects three pre-existing `3.14` literals in
`src/importance/mod.rs` through the default-deny `approx_constant` lint. The same
command with `-- -A clippy::approx_constant` passes with existing warnings.
Whole-tree `cargo fmt --all -- --check` reports pre-existing formatting in
`src/nbr/tifuknn/mod.rs`. All-target checking also encounters the historical,
fully commented `benchmark_leave_one_out` and `benchmark_shapley` sources, which
have no `main`; the two active benchmark targets were compiled and checked.
These unrelated sources were retained unchanged. New documentation and benchmark
evidence links resolve locally. The README already references a missing `LICENSE`
file; that unrelated baseline link remains unchanged. The advisory audit is not clean,
as detailed above.

### Bounded performance and numerical comparison

Baseline executables were built from `82cb2ad` using its standard root lockfile;
modern executables use this branch's standard root lockfile. Both use the same
release harnesses, datasets and arguments. Each timing case used five paired runs
with alternating execution order; allocation instrumentation used one additional
pair. Allocation and timing builds were separate (`--cfg yoochoose_alloc` only
for allocation runs). The timing build enables `--cfg cumulative_feature` for
the two cumulative harnesses.

The OTTO smoke uses the retained train/validation cohort, 2048 entities, 8
validation cases and 4 workers. The history case uses 32768 entities, 1000
iterations and 3 convergence checks. An initial 128-entity history smoke also
passed. Combined benchmark execution took approximately 22 seconds, well below
the 15-minute limit; compilation is excluded.

| Timing median | 82cb2ad | 1.1.0 |
| --- | ---: | ---: |
| OTTO whole process | 0.726925 s | 0.717741 s |
| OTTO index phase | 0.014596 s | 0.014092 s |
| OTTO iteration phase | 0.000130 s | 0.000109 s |
| History whole process | 0.203471 s | 0.202100 s |
| History accumulation phase | 0.155246 s | 0.154485 s |
| History convergence phase | 0.004514 s | 0.004486 s |

OTTO iteration allocations are identical: 128 calls / 770472 cumulative bytes.
History allocations are identical: 105 calls / 27199856 bytes, with zero
convergence allocations. OTTO load adds two allocations / 3824 bytes; sampled
parallel live peaks vary with scheduling (iteration peak 285664 versus 390320
bytes). This bounded smoke finds no material timing or allocation-scaling
regression; it is not an extensive campaign or a statistical performance claim.
All Shapley contribution bits match in every paired run. Maximum convergence
difference is below 1.4e-17 across both history sizes, within the existing 1e-12
comparison tolerance. HashMap/reduction ordering can account for these tiny
existing floating point differences.

Modern root SHA-256 values for the measured build:

- Cargo.toml: `0e26330cf15cc9fbbbbfa79ff2da2259d965c1da5a870a1a71e818c86a1798bd`
- Cargo.lock: `9ff1e66de8765707b98ea148f433561b9025c5e743d5fbd7cb6b711f39ac568a`

Representative checks do not establish all-dataset equivalence or cross-platform
performance. Python 3.10, other Python versions and non-Windows platforms were
not executed. Historical scalability claims remain backed by their original
unchanged evidence, not by this small upgrade comparison.
