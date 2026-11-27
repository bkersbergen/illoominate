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
