use crate::sessrec::types::SessionId;
use rayon::prelude::*;
use std::collections::HashMap;

/// Estimated sampling error of the vector mean, conditional on the baseline.
/// This is a plug-in standard error, not a confidence bound or a stopping guarantee.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AggregateError {
    pub mcse: f64,
    /// MCSE divided by the current mean's L2 norm; undefined at zero norm.
    pub normalized: Option<f64>,
}

pub(crate) struct OnlineMoments {
    count: usize,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl OnlineMoments {
    pub(crate) fn new(players: usize) -> Self {
        Self {
            count: 0,
            mean: vec![0.0; players],
            m2: vec![0.0; players],
        }
    }

    pub(crate) fn push(&mut self, sample: &[f64]) {
        assert_eq!(sample.len(), self.mean.len());
        self.count += 1;
        for ((mean, m2), &x) in self.mean.iter_mut().zip(&mut self.m2).zip(sample) {
            assert!(x.is_finite(), "Monte Carlo contributions must be finite");
            let delta = x - *mean;
            *mean += delta / self.count as f64;
            *m2 += delta * (x - *mean);
            assert!(
                mean.is_finite() && m2.is_finite(),
                "Monte Carlo moments overflowed"
            );
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.count
    }
    pub(crate) fn means(&self) -> &[f64] {
        &self.mean
    }

    pub(crate) fn aggregate_error(&self) -> Option<AggregateError> {
        if self.count < 2 {
            return None;
        }
        // trace(sample covariance / T); cross-player covariances do not enter
        // E[||mean - expectation||_2^2]. No T-by-N sample history is needed.
        let expected_squared_l2 = self
            .m2
            .iter()
            .map(|x| x.max(0.0) / (self.count - 1) as f64 / self.count as f64)
            .sum::<f64>();
        if !expected_squared_l2.is_finite() {
            return None;
        }
        let mcse = expected_squared_l2.sqrt();
        let norm = self.mean.iter().fold(0.0_f64, |norm, &x| norm.hypot(x));
        let normalized = (norm > 0.0 && norm.is_finite())
            .then(|| mcse / norm)
            .filter(|x| x.is_finite());
        Some(AggregateError { mcse, normalized })
    }
}

const WINDOW: usize = 100;

/// Iteration-major running means: each update/check scans contiguous storage.
/// The training keys are fixed, unique dense contribution indices on every push.
pub(crate) struct McHistory {
    // Keep the original hash traversal order for convergence summation.
    sessions: HashMap<SessionId, ()>,
    order: Vec<SessionId>,
    cumulative: Vec<f64>,
    final_sums: Vec<f64>,
    means: Vec<Vec<f64>>,
    iterations: usize,
}

impl McHistory {
    pub(crate) fn new(sessions: usize) -> Self {
        Self {
            sessions: HashMap::with_capacity(sessions),
            order: Vec::new(),
            cumulative: Vec::new(),
            final_sums: Vec::new(),
            means: Vec::with_capacity(WINDOW),
            iterations: 0,
        }
    }

    pub(crate) fn push(&mut self, keys: &[SessionId], contributions: &[f64]) {
        if self.iterations == 0 {
            for &key in keys {
                self.sessions.insert(key, ());
            }
            self.order = self.sessions.keys().copied().collect();
            self.cumulative = vec![0.0; self.order.len()];
            // Iterator::sum starts at -0.0; convergence starts at +0.0.
            self.final_sums = vec![-0.0; self.order.len()];
        }
        let slot = self.iterations % WINDOW;
        if self.means.len() < WINDOW {
            self.means.push(vec![0.0; self.order.len()]);
        }
        self.iterations += 1;
        let row = &mut self.means[slot];
        for (index, &key) in self.order.iter().enumerate() {
            let value = contributions[key as usize];
            self.cumulative[index] += value;
            self.final_sums[index] += value;
            row[index] = self.cumulative[index] / self.iterations as f64;
        }
    }

    pub(crate) fn error(&self, minimum: usize) -> f64 {
        if minimum < WINDOW {
            log::warn!("Warning: `qty_minimal_mc_iterations` should be 100 for real experiments.");
        }
        let iterations = if self.sessions.is_empty() {
            0
        } else {
            self.iterations
        };
        if iterations < minimum {
            return 1.0;
        }
        assert!(iterations > 0, "convergence requires a nonempty history");
        let window = iterations.min(WINDOW);
        let start = iterations - window;
        let last = &self.means[(iterations - 1) % WINDOW];
        (0..window)
            .into_par_iter()
            .filter_map(|iteration| {
                mean_normalized_error(
                    self.means[(start + iteration) % WINDOW]
                        .iter()
                        .copied()
                        .zip(last.iter().copied()),
                )
            })
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0.0)
    }

    pub(crate) fn into_means(self) -> HashMap<SessionId, f64> {
        self.order
            .into_iter()
            .zip(self.final_sums)
            .map(|(key, sum)| (key, sum / self.iterations as f64))
            .collect()
    }
}

pub(crate) fn mean_normalized_error(means: impl Iterator<Item = (f64, f64)>) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0;
    for (mean, last) in means {
        let divisor = if last.abs() < 1e-12 {
            1e-12
        } else {
            last.abs()
        };
        let value = ((mean - last) / divisor + 1e-12).abs();
        if !value.is_nan() {
            sum += value;
            count += 1;
        }
    }
    (count > 0).then(|| sum / count as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::importance::mc_utils::error_dataset;

    #[test]
    fn aggregate_squared_mcse_matches_exact_iid_mean_squared_error() {
        // Strongly anticorrelated players: no independence across players is assumed.
        let population = [[1.0, -1.0], [2.0, -2.0], [6.0, -6.0]];
        let expectation = [3.0, -3.0];
        let mut estimated = 0.0;
        let mut actual = 0.0;
        for first in population {
            for second in population {
                let mut moments = OnlineMoments::new(2);
                moments.push(&first);
                moments.push(&second);
                estimated += moments.aggregate_error().unwrap().mcse.powi(2) / 9.0;
                actual += moments
                    .means()
                    .iter()
                    .zip(expectation)
                    .map(|(x, mu)| (x - mu).powi(2))
                    .sum::<f64>()
                    / 9.0;
            }
        }
        assert!((estimated - actual).abs() < 1e-12);
    }

    #[test]
    fn online_moments_match_batch_mean_and_sample_mean_variance() {
        let samples = [
            [1.0, -3.0, 0.0],
            [4.0, 2.0, 0.0],
            [-2.0, 4.0, 0.0],
            [5.0, 1.0, 0.0],
        ];
        let mut moments = OnlineMoments::new(3);
        assert!(moments.aggregate_error().is_none());
        moments.push(&samples[0]);
        assert!(moments.aggregate_error().is_none());
        for sample in &samples[1..] {
            moments.push(sample);
        }
        let mut variance = 0.0;
        for i in 0..3 {
            let mean = samples.iter().map(|s| s[i]).sum::<f64>() / 4.0;
            assert!((moments.means()[i] - mean).abs() < 1e-14);
            variance += samples.iter().map(|s| (s[i] - mean).powi(2)).sum::<f64>() / 3.0 / 4.0;
        }
        let error = moments.aggregate_error().unwrap();
        assert!((error.mcse.powi(2) - variance).abs() < 1e-14);
        assert!((error.mcse - variance.sqrt()).abs() < 1e-14);
        let norm = moments.means().iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((error.normalized.unwrap() - variance.sqrt() / norm).abs() < 1e-14);
    }

    #[test]
    fn constant_and_zero_samples_have_zero_error_but_zero_norm_is_undefined() {
        for sample in [[0.0, 0.0], [0.5, -0.5], [f64::MAX, f64::MAX]] {
            let mut moments = OnlineMoments::new(2);
            for _ in 0..10 {
                moments.push(&sample);
            }
            let error = moments.aggregate_error().unwrap();
            assert_eq!(error.mcse, 0.0);
            assert_eq!(
                error.normalized,
                if sample[0] == 0.0 || sample[0] == f64::MAX {
                    None
                } else {
                    Some(0.0)
                }
            );
        }
    }

    #[test]
    #[should_panic(expected = "contributions must be finite")]
    fn nonfinite_samples_are_rejected() {
        OnlineMoments::new(1).push(&[f64::NAN]);
    }

    #[test]
    #[should_panic(expected = "moments overflowed")]
    fn overflowing_moments_are_rejected() {
        let mut moments = OnlineMoments::new(1);
        moments.push(&[f64::MAX]);
        moments.push(&[-f64::MAX]);
    }

    #[test]
    fn streaming_history_matches_retained_samples_bit_for_bit() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let keys: Vec<u32> = (0..23).collect();
                let mut retained: HashMap<u32, Vec<f64>> = HashMap::with_capacity(keys.len());
                let mut streaming = McHistory {
                    sessions: HashMap::with_capacity_and_hasher(
                        keys.len(),
                        retained.hasher().clone(),
                    ),
                    ..McHistory::new(keys.len())
                };
                for iteration in 0..1003 {
                    let values: Vec<_> = keys
                        .iter()
                        .map(|&key| match key {
                            17 => 0.0,
                            18 => -0.0,
                            19 => 1e-20,
                            20 => f64::NAN,
                            21 => f64::INFINITY,
                            22 => {
                                if iteration % 2 == 0 {
                                    1e100
                                } else {
                                    -1e100
                                }
                            }
                            _ => ((iteration * 37 + key as usize * 17) % 101) as f64 / 101.0 - 0.5,
                        })
                        .collect();
                    for &key in &keys {
                        retained.entry(key).or_default().push(values[key as usize]);
                    }
                    streaming.push(&keys, &values);
                    // Use the same hasher, insertion order and capacity so any
                    // rounding difference cannot hide behind session ordering.
                    assert_eq!(
                        streaming.sessions.keys().collect::<Vec<_>>(),
                        retained.keys().collect::<Vec<_>>()
                    );
                    if iteration < 205 || iteration % 97 == 0 || iteration == 1002 {
                        for minimum in [1, 100, 1004] {
                            assert_eq!(
                                streaming.error(minimum).to_bits(),
                                error_dataset(&retained, minimum).to_bits(),
                                "iteration={}, minimum={minimum}, threads={threads}",
                                iteration + 1
                            );
                        }
                    }
                    assert!(streaming.means.len() <= WINDOW);
                    assert!(streaming.means.iter().all(|row| row.len() == keys.len()));
                }
                let means = streaming.into_means();
                for (key, samples) in retained {
                    let expected = samples.iter().sum::<f64>() / samples.len() as f64;
                    assert_eq!(means[&key].to_bits(), expected.to_bits(), "session={key}");
                }
            });
        }
    }

    #[test]
    fn empty_history_preserves_minimum_and_empty_output() {
        let mut history = McHistory::new(0);
        assert_eq!(history.error(100), 1.0);
        for _ in 0..200 {
            history.push(&[], &[]);
        }
        assert_eq!(history.error(100), 1.0);
        assert!(history.into_means().is_empty());
    }

    #[test]
    #[should_panic(expected = "convergence requires a nonempty history")]
    fn empty_history_with_zero_minimum_preserves_panic() {
        McHistory::new(0).error(0);
    }
}
