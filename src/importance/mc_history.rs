use crate::sessrec::types::SessionId;
use rayon::prelude::*;
use std::collections::HashMap;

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
