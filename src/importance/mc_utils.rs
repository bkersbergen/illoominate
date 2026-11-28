use crate::importance::mc_history::mean_normalized_error;
use crate::importance::{Dataset, RetrievalBasedModel};
use crate::metrics::{Metric, MetricFactory};
use crate::sessrec::types::SessionId;
use crate::sessrec::vmisknn::Scored;
#[cfg(test)]
use itertools::Itertools;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::HashMap;

pub fn permutation<D: Dataset>(dataset: &D, seed: usize, iteration: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = dataset.collect_keys();
    shuffle_permutation(&mut ids, seed, iteration);
    ids
}

pub(crate) fn shuffle_permutation(ids: &mut [u32], seed: usize, iteration: usize) {
    let mut rng = StdRng::seed_from_u64((seed + iteration) as u64);
    ids.shuffle(&mut rng);
}

pub fn mean_tolerance_score_dataset<R: RetrievalBasedModel, D: Dataset>(
    model: &R,
    metric_factory: &MetricFactory,
    test: &D,
) -> (f64, f64) {
    // "Computes the average performance and its error using bagging."
    let mut scores = Vec::new();
    let keys = &test.collect_keys();
    let seed = 1;
    let mut rng = StdRng::seed_from_u64(seed);
    let how_many = metric_factory.config.length;

    let mut metric_binding = metric_factory.create_importance_metric();
    let metric = metric_binding.as_mut();
    for _ in 0..100 {
        let bag_idx: Vec<_> = (0..keys.len())
            .map(|_| keys[rng.gen_range(0..keys.len())])
            .collect();
        metric.reset();
        bag_idx.iter().for_each(|&key| {
            test.for_each_sequence(key, |query, actual_next_items| {
                let neighbors = model.retrieve_k(&query);
                let recommended_items = model.predict(&query, &neighbors, how_many);
                metric.add_slice(&recommended_items, actual_next_items);
            });
        });
        scores.push(metric.result())
    }
    let (mean_score, stddev_score) = mean_stddev(&scores);
    (mean_score, stddev_score)
}

#[cfg(test)]
fn mean_tolerance_score_dataset_reference<R: RetrievalBasedModel, D: Dataset>(
    model: &R,
    metric_factory: &MetricFactory,
    test: &D,
) -> (f64, f64) {
    // "Computes the average performance and its error using bagging."
    let mut scores = Vec::new();
    let keys = &test.collect_keys();
    let seed = 1;
    let mut rng = StdRng::seed_from_u64(seed);
    let how_many = metric_factory.config.length;

    let mut metric_binding = metric_factory.create_importance_metric();
    let metric = metric_binding.as_mut();
    for _ in 0..100 {
        let bag_idx: Vec<_> = (0..keys.len())
            .map(|_| keys[rng.gen_range(0..keys.len())])
            .collect();
        metric.reset();
        bag_idx.iter().for_each(|&key| {
            let dataset_entry = test.__get_entry__(key);
            for sequence in dataset_entry.sequences {
                let query = sequence.input;
                let actual_next_items = sequence.target;
                let neighbors = model.retrieve_k(&query);
                let recommended_items = model.predict(&query, &neighbors, how_many);
                metric.add(&recommended_items, &actual_next_items);
            }
        });
        scores.push(metric.result())
    }
    let (mean_score, stddev_score) = mean_stddev(&scores);
    (mean_score, stddev_score)
}

pub fn random_score_dataset<R: RetrievalBasedModel + Sync, D: Dataset + Sync>(
    model: &R,
    metric_factory: &MetricFactory,
    heldout: &D,
) -> (f64, f64) {
    let keys: Vec<u32> = {
        let mut k = heldout.collect_keys();
        k.sort();
        k
    };
    // Give the value of on initial untrained model
    // We permute the clicks in the `heldout` dataset.
    // Then evaluate 100 times and take the average of those runs as a result.
    // Capture lengths while reading each session once. Shuffled keys still
    // consume exactly the original RNG stream before the item shuffle.
    let mut lengths = HashMap::with_capacity(keys.len());
    let mut all_heldout_values = Vec::new();
    for &key in &keys {
        let items = heldout.__get_items__(key);
        lengths.insert(key, items.len());
        all_heldout_values.extend(items);
    }
    all_heldout_values.sort();

    let scores: Vec<f64> = (0..100)
        .into_par_iter()
        .enumerate()
        .map(|(iteration, _)| {
            let mut local_heldout_values = all_heldout_values.clone();
            let mut local_keys = keys.clone();

            let seed = (iteration as u64) + 1; // Unique seed for each iteration
            let mut local_rng = StdRng::seed_from_u64(seed);
            local_keys.shuffle(&mut local_rng);
            local_heldout_values.shuffle(&mut local_rng);

            let mut metric_binding: Box<dyn Metric + Send + Sync> =
                metric_factory.create_importance_metric();
            let metric = metric_binding.as_mut();

            let mut idx = 0;
            let mut query = Vec::new();
            let mut scored_session = Vec::new();

            local_keys.iter().for_each(|&key| {
                let max = idx + lengths[&key];
                scored_session.clear();
                scored_session.extend(
                    local_heldout_values[idx..max]
                        .iter()
                        .map(|&id| Scored::new(id, 1.0)),
                );
                let permuted_session_items = &scored_session;
                idx = max;
                query.clear();
                for pos in 1..permuted_session_items.len() {
                    query.push(permuted_session_items[pos - 1]);

                    let neighbors = model.retrieve_k(&query);
                    let recommended_items = model.predict(&query, &neighbors, 21);
                    metric.add_slice(&recommended_items, &permuted_session_items[pos..]);
                }
            });
            metric.result()
        })
        .collect();

    let (mean_score, stddev_score) = mean_stddev(&scores);
    (mean_score, stddev_score)
}

#[cfg(test)]
// Allocating reference keeps the original RNG, suffix and metric semantics.
fn random_score_dataset_reference<R: RetrievalBasedModel + Sync, D: Dataset + Sync>(
    model: &R,
    metric_factory: &MetricFactory,
    heldout: &D,
) -> (f64, f64) {
    let keys: Vec<u32> = {
        let mut k = heldout.collect_keys();
        k.sort();
        k
    };
    // Give the value of on initial untrained model
    // We permute the clicks in the `heldout` dataset.
    // Then evaluate 100 times and take the average of those runs as a result.
    let all_heldout_values: Vec<_> = keys
        .iter()
        .flat_map(|&key| heldout.__get_items__(key))
        .sorted()
        .collect();

    let scores: Vec<f64> = (0..100)
        .into_par_iter()
        .enumerate()
        .map(|(iteration, _)| {
            let mut local_heldout_values = all_heldout_values.clone();
            let mut local_keys = keys.clone();

            let seed = (iteration as u64) + 1; // Unique seed for each iteration
            let mut local_rng = StdRng::seed_from_u64(seed);
            local_keys.shuffle(&mut local_rng);
            local_heldout_values.shuffle(&mut local_rng);

            let mut metric_binding: Box<dyn Metric + Send + Sync> =
                metric_factory.create_importance_metric();
            let metric = metric_binding.as_mut();

            let mut idx = 0;
            let mut query = Vec::new();
            let mut actual_next_items = Vec::new();

            local_keys.iter().for_each(|&key| {
                let items = heldout.__get_items__(key);
                let max = idx + items.len();
                let permuted_session_items = &local_heldout_values[idx..max];
                idx = max;
                query.clear();
                for pos in 1..permuted_session_items.len() {
                    query.push(Scored::new(permuted_session_items[pos - 1], 1.0));

                    let neighbors = model.retrieve_k(&query);
                    let recommended_items = model.predict(&query, &neighbors, 21);
                    actual_next_items.clear();
                    actual_next_items.extend(
                        permuted_session_items[pos..]
                            .iter()
                            .map(|&id| Scored::new(id, 1.0)),
                    );

                    metric.add(&recommended_items, &actual_next_items);
                }
            });
            metric.result()
        })
        .collect();

    let (mean_score, stddev_score) = mean_stddev(&scores);
    (mean_score, stddev_score)
}

pub fn mean_stddev(data: &[f64]) -> (f64, f64) {
    fn mean(data: &[f64]) -> f64 {
        let sum: f64 = data.iter().sum();
        sum / data.len() as f64
    }

    let meanval = mean(data);
    let variance: f64 =
        data.iter().map(|&x| (x - meanval).powi(2)).sum::<f64>() / data.len() as f64;
    (meanval, variance.sqrt())
}

/// Calculates convergence from equally long per-session contribution histories.
/// Only the last 100 running means are needed, so scratch space is bounded by
/// the number of sessions times 100, independently of the history length.
pub fn error_dataset(mem: &HashMap<SessionId, Vec<f64>>, qty_minimal_mc_iterations: usize) -> f64 {
    if qty_minimal_mc_iterations < 100 {
        log::warn!("Warning: `qty_minimal_mc_iterations` should be 100 for real experiments.");
    }
    let num_iterations = mem.values().next().map_or(0, Vec::len);
    if num_iterations < qty_minimal_mc_iterations {
        return 1.0;
    }
    assert!(
        num_iterations > 0,
        "convergence requires a nonempty history"
    );

    let window = num_iterations.min(100);
    let start = num_iterations - window;
    // Keep HashMap iteration order: the mean error must sum sessions in the same
    // order as the full-history implementation, including floating-point rounding.
    let histories: Vec<_> = mem.values().collect();
    let mut trailing_means = vec![0.0; histories.len() * window];
    trailing_means
        .par_chunks_mut(window)
        .zip(histories.par_iter())
        .for_each(|(means, history)| {
            assert_eq!(
                history.len(),
                num_iterations,
                "histories must have equal lengths"
            );
            let mut sum = 0.0;
            for (iteration, value) in history.iter().enumerate() {
                sum += value;
                if iteration >= start {
                    means[iteration - start] = sum / (iteration + 1) as f64;
                }
            }
        });

    (0..window)
        .into_par_iter()
        .filter_map(|iteration| {
            mean_normalized_error(
                trailing_means
                    .chunks_exact(window)
                    .map(|means| (means[iteration], means[window - 1])),
            )
        })
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or(0.0)
}

#[cfg(test)]
mod random_score_test {
    use super::*;

    #[test]
    fn seeded_permutation_matches_1_0_0() {
        // Captured with rand 0.8.5; protects the scientific sampling contract.
        let mut ids: Vec<u32> = (0..31).collect();
        shuffle_permutation(&mut ids, 41, 1);
        assert_eq!(
            ids,
            [
                14, 25, 21, 27, 19, 26, 3, 30, 1, 17, 20, 18, 6, 11, 5, 8, 10, 0, 2, 12, 28, 13,
                22, 9, 24, 16, 23, 29, 7, 15, 4
            ]
        );
    }

    use crate::metrics::{product_info::ProductInfo, MetricConfig, MetricType};
    use crate::sessrec::{types::SessionDataset, vmisknn::VMISKNN};
    use std::collections::HashSet;

    #[test]
    fn reusable_random_score_inputs_preserve_mean_and_deviation() {
        let train = SessionDataset {
            sessions: (0..16)
                .map(|id| {
                    let items = (0..8).map(|pos| (id as u64 * 7 + pos * 3) % 16).collect();
                    (id, (items, id as usize))
                })
                .collect(),
        };
        let heldout = SessionDataset {
            sessions: [
                vec![],
                vec![1],
                vec![2, 3, 2],
                vec![4, 5, 6, 7, 8, 9, 10, 11],
                vec![12, 13],
                vec![2, 4, 6, 8, 10],
            ]
            .into_iter()
            .enumerate()
            .map(|(id, items)| (id as u32, (items, id)))
            .collect(),
        };
        let model = VMISKNN::fit_dataset(&train, 16, 4, 1.0);
        // Captured from the allocating implementation before input reuse.
        // Unequal lengths, empty/singleton sessions and repeated items expose
        // stale prefixes/targets; both statistics must preserve their rounding.
        let config = MetricConfig {
            importance_metric: MetricType::MRR,
            evaluation_metrics: vec![],
            length: 5,
            alpha: 0.8,
        };
        let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let actual = pool.install(|| random_score_dataset(&model, &factory, &heldout));
            assert_eq!(actual.0.to_bits(), 0x3fc25d6d84ecc9af);
            assert_eq!(actual.1.to_bits(), 0x3fb21953862cfbdb);
        }
        for metric_type in [
            MetricType::F1score,
            MetricType::HitRate,
            MetricType::MRR,
            MetricType::Precision,
            MetricType::Recall,
            MetricType::SustainableMrr,
            MetricType::SustainableNdcg,
            MetricType::SustainabilityCoverageTerm,
            MetricType::Ndcg,
        ] {
            let config = MetricConfig {
                importance_metric: metric_type,
                ..config.clone()
            };
            let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::from([2, 4, 8])));
            for workers in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap();
                let (actual, expected) = pool.install(|| {
                    (
                        random_score_dataset(&model, &factory, &heldout),
                        random_score_dataset_reference(&model, &factory, &heldout),
                    )
                });
                let actual_bagged = mean_tolerance_score_dataset(&model, &factory, &heldout);
                let expected_bagged =
                    mean_tolerance_score_dataset_reference(&model, &factory, &heldout);
                assert_eq!(actual_bagged.0.to_bits(), expected_bagged.0.to_bits());
                assert_eq!(actual_bagged.1.to_bits(), expected_bagged.1.to_bits());
                assert_eq!(
                    actual.0.to_bits(),
                    expected.0.to_bits(),
                    "{:?} mean",
                    config.importance_metric
                );
                assert_eq!(
                    actual.1.to_bits(),
                    expected.1.to_bits(),
                    "{:?} deviation",
                    config.importance_metric
                );
            }
        }
    }
}

#[cfg(test)]
// Full-matrix reference retained to check rounding and scientific equivalence.
fn error(mem: &Vec<Vec<f64>>, qty_minimal_mc_iterations: usize) -> f64 {
    if qty_minimal_mc_iterations < 100 {
        log::warn!("Warning: `qty_minimal_mc_iterations` should be 100 for real experiments.");
    }
    if mem.len() < qty_minimal_mc_iterations {
        log::debug!(
            "mem length {} is below qty_minimal_mc_iterations: {}. Returning 1.0 error",
            mem.len(),
            qty_minimal_mc_iterations
        );
        return 1.0;
    }

    // Calculate cumulative sums (cumsum)
    let cumsum: Vec<Vec<f64>> = cumsum(mem);

    // Compute all_vals by dividing cumulative sums by the number of iterations so far
    let all_vals: Vec<Vec<f64>> = cumsum
        .into_par_iter()
        .enumerate()
        .map(|(i, session_importances)| {
            session_importances
                .into_iter()
                .map(|val| val / (i + 1) as f64)
                .collect()
        })
        .collect();

    // Get the start index of the last 100 rows
    let start_index = if all_vals.len() > 100 {
        log::debug!("mem length {} > 100 using last 100 iterations", mem.len());
        all_vals.len() - 100
    } else {
        0
    };

    // Retrieve the last vector in `all_vals` for standardization
    let max_value = if let Some(last_importance_for_all_sessions) = all_vals.last() {
        let last_importance_for_all_sessions = last_importance_for_all_sessions.clone();

        // Calculate the max error across the last 100 rows in parallel
        all_vals[start_index..]
            .par_iter()
            .filter_map(|importance_for_sessions_run| {
                // Normalize each session importance with respect to the last vector
                let valid_values: Vec<f64> = importance_for_sessions_run
                    .iter()
                    .zip(&last_importance_for_all_sessions)
                    .map(|(importance, &last_importance)| {
                        let divisor = if last_importance.abs() < 1e-12 {
                            1e-12
                        } else {
                            last_importance.abs()
                        };

                        ((*importance - last_importance) / divisor + 1e-12).abs()
                    })
                    .filter(|&x| !x.is_nan())
                    .collect();

                // Calculate mean of valid values if non-empty
                if !valid_values.is_empty() {
                    Some(valid_values.iter().sum::<f64>() / valid_values.len() as f64)
                } else {
                    None
                }
            })
            // Filter out any remaining None values
            .filter_map(Some)
            .max_by(|a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0.0)
    } else {
        log::error!("no last MC iteration data");
        0.0
    };

    max_value
}
#[cfg(test)]
fn cumsum(v: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let num_columns = v[0].len();
    let num_rows = v.len();

    // Calculate cumulative sums in parallel for each column
    let column_sums: Vec<Vec<f64>> = (0..num_columns)
        .into_par_iter()
        .map(|col_idx| {
            let mut column_cumsum = Vec::with_capacity(num_rows);
            let mut sum = 0.0;
            for row_idx in 0..num_rows {
                sum += v[row_idx][col_idx];
                column_cumsum.push(sum);
            }
            column_cumsum
        })
        .collect();

    // Transpose column_sums to get the final cumulative_sums matrix
    let mut cumulative_sums = vec![vec![0.0; num_columns]; num_rows];
    for col_idx in 0..num_columns {
        for row_idx in 0..num_rows {
            cumulative_sums[row_idx][col_idx] = column_sums[col_idx][row_idx];
        }
    }

    cumulative_sums
}

#[cfg(test)]
mod error_test {
    use super::*;

    #[test]
    fn bounded_convergence_matches_full_history_bit_for_bit() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for iterations in [1, 99, 100, 101, 237, 1000] {
                    let mut histories: HashMap<SessionId, Vec<f64>> = (0..17)
                        .map(|key| {
                            let values = (0..iterations)
                                .map(|i| ((i * 37 + key * 17) % 101) as f64 / 101.0 - 0.5)
                                .collect();
                            (key as SessionId, values)
                        })
                        .collect();
                    histories.insert(17, vec![0.0; iterations]);
                    histories.insert(18, vec![1e-20; iterations]);
                    histories.insert(19, vec![f64::NAN; iterations]);
                    histories.insert(20, vec![f64::INFINITY; iterations]);
                    // Transpose in the same session order as the production call.
                    let rows: Vec<Vec<f64>> = (0..iterations)
                        .map(|i| histories.values().map(|values| values[i]).collect())
                        .collect();
                    for minimum in [1, 100, iterations + 1] {
                        assert_eq!(
                            error_dataset(&histories, minimum).to_bits(),
                            error(&rows, minimum).to_bits(),
                            "iterations={iterations}, minimum={minimum}, threads={threads}"
                        );
                    }
                }
            });
        }
    }

    #[test]
    fn empty_history_below_minimum_is_not_converged() {
        assert_eq!(error_dataset(&HashMap::new(), 100), 1.0);
        assert_eq!(error_dataset(&HashMap::from([(1, Vec::new())]), 100), 1.0);
    }

    #[test]
    fn histories_without_valid_normalized_errors_return_zero() {
        let histories = HashMap::from([(1, vec![f64::NAN; 101]), (2, vec![f64::INFINITY; 101])]);
        assert_eq!(error_dataset(&histories, 100), 0.0);
    }

    #[test]
    fn should_datapoint_cumsum() {
        let v: Vec<Vec<f64>> = vec![
            vec![0.3, 0.2, 0.5],
            vec![0.2, 0.5, 0.3],
            vec![0.1, 0.2, 0.1],
            vec![0.5, 0.5, 0.1],
        ];
        let result = cumsum(&v);
        let expected = vec![
            [0.3, 0.2, 0.5],
            [0.5, 0.7, 0.8],
            [0.6, 0.8999999999999999, 0.9],
            [1.1, 1.4, 1.0],
        ];
        assert_eq!(result, expected);
    }

    #[test]
    fn should_convergence_error_same_as_python() {
        // each vector represents one shapley iteration.
        let v: Vec<Vec<f64>> = vec![
            vec![0.3, 0.2, 0.5],
            vec![0.2, 0.5, 0.3],
            vec![0.1, 0.2, 0.1],
            vec![0.5, 0.5, 0.1],
        ];
        let error = error(&v, 1);
        let python_error = 0.5064935064916548;
        assert!((python_error - error).abs() < 0.00000000001);
    }

    #[test]
    fn should_proof_same_error_datapoint_vs_dataset() {
        let my_datapoint: Vec<Vec<f64>> = vec![
            vec![0.3, 0.2, 0.5],
            vec![0.2, 0.5, 0.3],
            vec![0.1, 0.2, 0.1],
            vec![0.5, 0.5, 0.1],
        ];
        let datapoint_error = error(&my_datapoint, 1);

        let mut my_dataset = HashMap::new();
        my_dataset.insert(1 as SessionId, vec![0.3, 0.2, 0.1, 0.5]);
        my_dataset.insert(2 as SessionId, vec![0.2, 0.5, 0.2, 0.5]);
        my_dataset.insert(3 as SessionId, vec![0.5, 0.3, 0.1, 0.1]);

        let dataset_error = error_dataset(&my_dataset, 1);

        log::info!("datapoint_error: {:?}", datapoint_error);
        log::info!("dataset_error: {:?}", dataset_error);
        assert_eq!(datapoint_error, dataset_error);
    }
}
