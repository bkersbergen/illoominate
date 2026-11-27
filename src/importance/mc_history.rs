use crate::sessrec::types::SessionId;
use rayon::prelude::*;
use std::collections::HashMap;

const WINDOW: usize = 100;

struct SessionHistory {
    cumulative_sum: f64,
    final_sum: f64,
    iterations: usize,
    means: Vec<f64>,
}

impl SessionHistory {
    fn new() -> Self {
        Self {
            cumulative_sum: 0.0,
            // Match Iterator::sum's identity, including an all-negative-zero history.
            final_sum: -0.0,
            iterations: 0,
            means: Vec::with_capacity(WINDOW),
        }
    }

    fn push(&mut self, contribution: f64) {
        // Keep both original sequential sums: convergence starts at +0.0,
        // while final importance uses Iterator::sum, which starts at -0.0.
        self.cumulative_sum += contribution;
        self.final_sum += contribution;
        self.iterations += 1;
        let mean = self.cumulative_sum / self.iterations as f64;
        if self.means.len() < WINDOW {
            self.means.push(mean);
        } else {
            self.means[(self.iterations - 1) % WINDOW] = mean;
        }
    }
}

/// Retain only the running means used by convergence, plus sequential totals.
/// Contributions must contain one value for every training key on each push.
pub(crate) struct McHistory {
    sessions: HashMap<SessionId, SessionHistory>,
    iterations: usize,
}

impl McHistory {
    pub(crate) fn new(sessions: usize) -> Self {
        Self {
            sessions: HashMap::with_capacity(sessions),
            iterations: 0,
        }
    }

    pub(crate) fn push(&mut self, keys: &[SessionId], contributions: &[f64]) {
        for &key in keys {
            self.sessions
                .entry(key)
                .or_insert_with(SessionHistory::new)
                .push(contributions[key as usize]);
        }
        self.iterations += 1;
    }

    pub(crate) fn error(&self, minimum: usize) -> f64 {
        if minimum < WINDOW {
            log::warn!("Warning: `qty_minimal_mc_iterations` should be 100 for real experiments.");
        }
        // An empty training set has no samples, even after empty pushes.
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
        // Preserve the original HashMap session traversal and summation order.
        let histories: Vec<_> = self.sessions.values().collect();
        (0..window)
            .into_par_iter()
            .filter_map(|iteration| {
                mean_normalized_error(histories.iter().map(|history| {
                    (
                        history.means[(start + iteration) % WINDOW],
                        history.means[(iterations - 1) % WINDOW],
                    )
                }))
            })
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0.0)
    }

    pub(crate) fn into_means(self) -> HashMap<SessionId, f64> {
        self.sessions
            .into_iter()
            .map(|(key, history)| (key, history.final_sum / history.iterations as f64))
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
                    iterations: 0,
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
                    for history in streaming.sessions.values() {
                        assert!(history.means.len() <= WINDOW);
                        assert_eq!(history.means.capacity(), WINDOW);
                    }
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
