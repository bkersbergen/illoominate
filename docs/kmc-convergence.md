# KMC convergence

`convergence_method` is the only new option: `"mcse"` (default) or `"mape"`.
Existing threshold (0.1), maximum (1000), minimum (100), check interval (10),
and seed (42) defaults remain. A zero threshold uses the full iteration budget.
Results retain the existing ID and score columns.

For permutation contribution vectors X_t, MCSE uses Welford updates for the
mean and per-player sample variance. Its stopping statistic is
`sqrt(sum(sample_variance) / T) / norm(mean, 2)`.
It requires at least two samples; zero or nonfinite mean norm cannot pass.
Cross-player covariances do not enter the expected squared L2 error of the mean.
Memory is O(N); the check runs only at the configured interval.

MAPE preserves the original Data Shapley running-mean criterion: the maximum
mean normalized absolute change over the last 100 running means, with the
existing 1e-12 denominator floor and epsilon convention. Its history is bounded
by O(100 N). Both methods respect the configured minimum iteration count.
These are stopping diagnostics, not confidence bounds; MCSE is conditional on
the computed baseline and excludes baseline-estimation uncertainty.

Both recommendation models allocate the random baseline internally as b/N per
player in every permutation. The old first-player correction has expectation
b/N, so this preserves expected values and each permutation's total attribution
while removing the random choice of baseline recipient. It does not guarantee lower
total variance: covariance with the marginal contribution also matters.
The existing baseline estimator itself remains unchanged.

```python
values = illoominate.data_shapley_values(train, valid, "vmis", "mrr@21",
    {"m": 100, "k": 20, "convergence_method": "mcse"})
# Use "mape" for the original convergence criterion; TIFU uses the same option.
```

```rust
use illoominate::importance::{Importance, k_mc_shapley::{KMcShapley, ConvergenceMethod}};
let algorithm = KMcShapley::new(0.1, 1000, 42)
    .with_convergence_method(ConvergenceMethod::Mape);
let values = algorithm.compute_importance(&model, &metrics, &train, &valid);
```

Existing Rust constructors and estimation entry points remain. Python string
parsing stays at the Python boundary. Training IDs retain the existing dense
0..N-1 requirement and mapping order. Finite-budget values can change because
baseline allocation changes each sample; MCSE also changes the stopping time.
MAPE retains the published stopping criterion, with analytical allocation in
both modes; it does not reproduce the original finite-budget samples.

## Scope and assumptions

Write the existing uncorrected permutation vector as A(pi), with frozen baseline
b and N players. The original sample is X_i = A_i(pi) - b I(i is first).
The new sample is Z_i = A_i(pi) - b/N. Uniform permutations give
E[X_i] = E[Z_i], and sum(X) = sum(Z) for every permutation. This argument
requires no change to neighbors, tie handling, aggregation, or metrics, and
holds even when A is path dependent. It preserves the existing estimator's
expectation, without proving that expectation equals the intended Shapley value.

For IID permutation vectors with finite second moments, conditional on the
fitted model, validation set, and computed baseline, aggregate MCSE is the square
root of an estimate of trace(Cov(Z)/T) = E[||mean(Z)-E[Z]||_2^2]. The squared MCSE
is unbiased at a fixed budget; its root and relative normalization are plug-in
estimates.
Independence is needed across sampled permutations, not across players. Seeded
pseudorandom shuffles approximate this sampling assumption. Optional stopping
introduces selection effects; no time-uniform coverage or accuracy guarantee is
claimed. Near-zero mean norms can prevent stopping or make relative error large.
At least two samples are needed. Nonfinite samples or overflowing online moments
are rejected rather than treated as convergence.

Estimator correctness, systematic bias, baseline-estimation uncertainty, and
validation-set generalization error are outside this diagnostic. The existing
candidate universe, ties, floating-point aggregation and metric definitions
remain unchanged. No accuracy or ranking results from the separately preserved
corrected estimator are claimed for this integration.
