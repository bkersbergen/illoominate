use indicatif::{ProgressBar, ProgressStyle};
use rayon::current_num_threads;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::IsTerminal;
use std::marker::{Send, Sync};
use std::time::Instant;

use crate::importance::candidate_neighbors::CandidateNeighbors;
use crate::importance::mc_history::McHistory;
use crate::importance::mc_utils::random_score_dataset;
use crate::importance::{mc_utils, Dataset, Importance, RetrievalBasedModel, RetrievalWorkspace};

use crate::metrics::MetricFactory;

struct IterationWorkspace {
    training_keys: Vec<u32>,
    permuted_keys: Vec<u32>,
    permutation_index: Vec<usize>,
}

impl IterationWorkspace {
    fn new(training_keys: Vec<u32>) -> Self {
        Self {
            permuted_keys: training_keys.clone(),
            permutation_index: vec![0; training_keys.len()],
            training_keys,
        }
    }

    fn shuffle(&mut self, seed: usize, iteration: usize) {
        // Restart from the dataset's original order for each independently seeded
        // permutation. Training IDs use the existing dense 0..len contract.
        self.permuted_keys.copy_from_slice(&self.training_keys);
        mc_utils::shuffle_permutation(&mut self.permuted_keys, seed, iteration);
        for (position, &key) in self.permuted_keys.iter().enumerate() {
            self.permutation_index[key as usize] = position;
        }
    }
}

enum ProgressReporter {
    Bar(ProgressBar),
    Log {
        started_at: Instant,
        last_reported_at: Instant,
    },
}

impl ProgressReporter {
    fn new(max_iterations: usize) -> Self {
        if std::io::stderr().is_terminal() {
            let bar = ProgressBar::new(max_iterations as u64);
            bar.set_style(
                ProgressStyle::default_bar()
                    .template("{msg} | Monte Carlo Iteration: {pos} | Elapsed: {elapsed_precise} | ETA (worst case): {eta_precise}")
                    .unwrap(),
            );
            Self::Bar(bar)
        } else {
            let now = Instant::now();
            Self::Log {
                started_at: now,
                last_reported_at: now,
            }
        }
    }

    fn report(&mut self, iteration: usize, max_iterations: usize, message: &str, force: bool) {
        match self {
            Self::Bar(bar) => {
                bar.set_message(message.to_owned());
                bar.inc(1);
            }
            Self::Log {
                started_at,
                last_reported_at,
            } => {
                let now = Instant::now();
                if force || now.duration_since(*last_reported_at).as_secs_f64() >= 5.0 {
                    log::info!(
                        "KMC-Shapley progress: {iteration}/{max_iterations} iterations | elapsed: {:.1}s | {message}",
                        now.duration_since(*started_at).as_secs_f64()
                    );
                    *last_reported_at = now;
                }
            }
        }
    }

    fn finish(&mut self, actual_iterations: usize, message: &str) {
        match self {
            Self::Bar(bar) => {
                bar.set_length(actual_iterations as u64);
                bar.finish_with_message(message.to_owned());
            }
            Self::Log { started_at, .. } => {
                log::info!(
                    "KMC-Shapley finished after {actual_iterations} iterations in {:.1}s | {message}",
                    started_at.elapsed().as_secs_f64()
                );
            }
        }
    }
}

pub struct KMcShapley {
    error: f64,
    max_shapley_num_iterations: usize,
    convergence_check_every: usize,
    min_shapley_num_iterations: usize,
    seed: usize,
}

impl KMcShapley {
    pub fn new(error: f64, max_shapley_num_iterations: usize, seed: usize) -> Self {
        Self::with_convergence(error, max_shapley_num_iterations, 10, 100, seed)
    }

    pub fn with_convergence(
        error: f64,
        max_shapley_num_iterations: usize,
        convergence_check_every: usize,
        min_shapley_num_iterations: usize,
        seed: usize,
    ) -> Self {
        Self {
            error,
            max_shapley_num_iterations,
            convergence_check_every: convergence_check_every.max(1),
            min_shapley_num_iterations,
            seed,
        }
    }
}

impl KMcShapley {
    /// Compute using all training identifiers in their original dataset order.
    /// Training IDs must be unique and dense in `0..training_keys.len()`,
    /// as required by the existing importance workspace representation.
    pub fn compute_importance_for_population<
        R: RetrievalBasedModel + Send + Sync,
        D: Dataset + Sync,
    >(
        &self,
        model: &R,
        metric_factory: &MetricFactory,
        training_keys: Vec<u32>,
        valid: &D,
    ) -> HashMap<u32, f64> {
        importance_kmc_dataset::<R, D>(
            model,
            metric_factory,
            training_keys,
            valid,
            self.error,
            self.max_shapley_num_iterations,
            self.convergence_check_every,
            self.min_shapley_num_iterations,
            self.seed,
        )
    }
}

impl Importance for KMcShapley {
    fn compute_importance<R: RetrievalBasedModel + Send + Sync, D: Dataset + Sync>(
        &self,
        model: &R,
        metric_factory: &MetricFactory,
        train: &D,
        valid: &D,
    ) -> HashMap<u32, f64> {
        self.compute_importance_for_population(model, metric_factory, train.collect_keys(), valid)
    }
}

fn importance_kmc_dataset<R: RetrievalBasedModel + Send + Sync, D: Dataset + Sync>(
    model: &R,
    metric_factory: &MetricFactory,
    training_keys: Vec<u32>,
    valid: &D,
    convergence_threshold: f64,
    max_shapley_num_iterations: usize,
    convergence_check_every: usize,
    min_shapley_num_iterations: usize,
    seed: usize,
) -> HashMap<u32, f64> {
    let mut mem_tmc = McHistory::new(training_keys.len());
    log::info!("random_score_dataset()");
    log::info!("metric_factory: {:?}", metric_factory);
    let (random_score, _random_stddev_score) = random_score_dataset(model, metric_factory, valid);
    log::info!(
        "random_score: {:.4} _random_stddev_score: {:.4}",
        random_score,
        _random_stddev_score
    );
    let mut qty_actual_iterations = 0;
    log::info!("Running with {} Rayon threads", current_num_threads());

    let mut progress = ProgressReporter::new(max_shapley_num_iterations);
    let mut last_message: String = String::new();
    let mut mc_error = f64::INFINITY;
    let mut workspace = IterationWorkspace::new(training_keys);
    while qty_actual_iterations < max_shapley_num_iterations {
        let iter_start = Instant::now();
        qty_actual_iterations += 1;
        workspace.shuffle(seed, qty_actual_iterations);
        let marginal_contribs = one_iteration_with_permutation(
            model,
            metric_factory,
            valid,
            random_score,
            &workspace.permuted_keys,
            &workspace.permutation_index,
        );

        let performance: f64 = marginal_contribs.par_iter().sum();

        mem_tmc.push(&workspace.training_keys, &marginal_contribs);
        let duration = iter_start.elapsed().as_secs_f64();
        let current_message: String = format!(
            "Time/iter: {:.1}s | Metric Score: {:.3} | MC error: {:.1} (goal: {:.1})",
            duration, performance, mc_error, convergence_threshold
        );

        last_message.clear();
        last_message.push_str(&current_message.clone());

        let should_force_report = qty_actual_iterations == 1
            || qty_actual_iterations == max_shapley_num_iterations
            || qty_actual_iterations % convergence_check_every == 0;
        progress.report(
            qty_actual_iterations,
            max_shapley_num_iterations,
            &last_message,
            should_force_report,
        );

        if qty_actual_iterations % convergence_check_every == 0
            && qty_actual_iterations >= min_shapley_num_iterations
        {
            mc_error = mem_tmc.error(min_shapley_num_iterations);
            log::debug!("mc_error: {:?}", mc_error);
            if mc_error < convergence_threshold {
                break;
            }
        }
    }
    progress.finish(qty_actual_iterations, &last_message);

    mem_tmc.into_means()
}

#[allow(non_snake_case)]
pub fn one_iteration_dataset<R: RetrievalBasedModel + Send + Sync, D: Dataset + Sync>(
    model: &R,
    metric_factory: &MetricFactory,
    train: &D,
    valid: &D,
    random_score: f64,
    seed: usize,
    iteration: usize,
) -> Vec<f64> {
    let training_keys_permuted = mc_utils::permutation(train, seed, iteration);
    let mut permutation_index = vec![0; training_keys_permuted.len()];
    for (position, &key) in training_keys_permuted.iter().enumerate() {
        permutation_index[key as usize] = position;
    }
    one_iteration_with_permutation(
        model,
        metric_factory,
        valid,
        random_score,
        &training_keys_permuted,
        &permutation_index,
    )
}

#[allow(non_snake_case)]
fn one_iteration_with_permutation<R: RetrievalBasedModel + Send + Sync, D: Dataset + Sync>(
    model: &R,
    metric_factory: &MetricFactory,
    valid: &D,
    random_score: f64,
    training_keys_permuted: &[u32],
    permutation_index: &[usize],
) -> Vec<f64> {
    let qty_training_keys = training_keys_permuted.len();
    let validation_keys = valid.collect_keys();
    // Each task owns one dense accumulator; at most P tasks claim sessions.
    let next_session = std::sync::atomic::AtomicUsize::new(0);
    let mut contributions = (0..current_num_threads().min(validation_keys.len()))
        .into_par_iter()
        .map(|_| {
            let mut local_contributions: Vec<f64> = vec![0.0; qty_training_keys];
            loop {
                let index = next_session.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&key) = validation_keys.get(index) else {
                    break;
                };
                let mut recommended_items = Vec::new();
                let mut retrieval = model.retrieval_workspace();
                let mut candidate_neighbors = CandidateNeighbors::new(model.k());
                let mut agg = model.create_preaggregate();
                let mut sequence_index = 0;
                valid.for_each_sequence(key, |input, target| {
                    let N_q = retrieval.retrieve_all(input);
                    N_q.sort_by_key(|session_score| permutation_index[session_score.id as usize]);

                    candidate_neighbors.clear();
                    let mut prev_score = 0.0;

                    let metric_binding = metric_factory.create_importance_metric();
                    let metric = metric_binding.as_ref();

                    if sequence_index != 0 {
                        model.reset_preaggregate(&mut agg);
                    }

                    for neighbor in N_q.iter().copied() {
                        let (topk_updated, dropped_out) = candidate_neighbors.offer(neighbor);
                        if topk_updated {
                            &model.add_to_preaggregate(&mut agg, &input, &neighbor);

                            if dropped_out.is_some() {
                                &model.remove_from_preaggregate(
                                    &mut agg,
                                    &input,
                                    &dropped_out.unwrap(),
                                );
                            }

                            model.generate_from_preaggregate_into(
                                input,
                                &agg,
                                &mut recommended_items,
                            );
                            let metric_result = metric.compute_slice(&recommended_items, target);

                            let new_score = metric_result - prev_score;
                            prev_score = metric_result;
                            local_contributions[neighbor.id as usize] += new_score
                        }
                    }
                    sequence_index += 1;
                });
            }
            local_contributions
        })
        .reduce_with(|mut left, right| {
            for (sum, value) in left.iter_mut().zip(right) {
                *sum += value;
            }
            left
        })
        .unwrap_or_else(|| vec![0.0; qty_training_keys]);

    let qty_evaluations = valid.num_interactions();

    // Parallelize the normalization of contributions
    contributions.par_iter_mut().for_each(|contribution| {
        *contribution /= qty_evaluations as f64;
    });

    // subtract the random score from the first session in the permuted list
    contributions[training_keys_permuted[0] as usize] -= random_score;
    log::debug!("----------------------------------------------------------------Illoominate K-MC-Shapley------------------------------------------------------------------------------------");
    contributions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{product_info::ProductInfo, MetricConfig, MetricType};
    use crate::sessrec::vmisknn::Scored;
    use crate::sessrec::{types::SessionDataset, vmisknn::VMISKNN};
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn reused_permutations_restart_from_dataset_order() {
        let dataset = SessionDataset {
            sessions: (0..32).map(|id| (id, (vec![1, 2], 0))).collect(),
        };
        let mut workspace = IterationWorkspace::new(dataset.collect_keys());
        // Nonconsecutive and repeated iterations catch accidentally shuffling
        // the preceding permutation instead of the original dataset order.
        for seed in [0, 42] {
            for iteration in [1, 2, 120, 1] {
                workspace.shuffle(seed, iteration);
                assert_eq!(
                    workspace.permuted_keys,
                    mc_utils::permutation(&dataset, seed, iteration)
                );
                for key in 0..32 {
                    assert_eq!(
                        workspace.permuted_keys[workspace.permutation_index[key]],
                        key as u32
                    );
                }
            }
        }
    }

    #[test]
    fn batched_contributions_match_independent_session_evaluations() {
        let train = SessionDataset {
            sessions: (0..32)
                .map(|id| {
                    (
                        id,
                        (
                            (0..8).map(|p| (id as u64 * 3 + p) % 40).collect(),
                            id as usize,
                        ),
                    )
                })
                .collect(),
        };
        let valid = SessionDataset {
            sessions: (0..129)
                .map(|id| {
                    (
                        id,
                        (
                            (0..(2 + id % 11))
                                .map(|p| ((id * 7 + p) % 43) as u64)
                                .collect(),
                            id as usize,
                        ),
                    )
                })
                .collect(),
        };
        let model = VMISKNN::fit_dataset(&train, 32, 5, 1.0);
        let config = MetricConfig {
            importance_metric: MetricType::MRR,
            evaluation_metrics: vec![],
            length: 21,
            alpha: 0.8,
        };
        let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
        for threads in [1, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for seed in [1, 42] {
                let mut expected = vec![0.0; train.len()];
                for (&key, session) in &valid.sessions {
                    let single = SessionDataset {
                        sessions: HashMap::from([(key, session.clone())]),
                    };
                    let values = pool.install(|| {
                        one_iteration_dataset(&model, &factory, &train, &single, 0.0, seed, 1)
                    });
                    for (sum, value) in expected.iter_mut().zip(values) {
                        *sum += value * single.num_interactions() as f64
                            / valid.num_interactions() as f64;
                    }
                }
                let actual = pool.install(|| {
                    one_iteration_dataset(&model, &factory, &train, &valid, 0.0, seed, 1)
                });
                assert!(expected.iter().any(|value| value.abs() > 1e-6));
                for (actual, expected) in actual.into_iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() <= 1e-12,
                        "threads={threads}, seed={seed}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    // Deliberately use the trait's allocating retrieval, prediction and reset
    // fallbacks to exercise compatibility with models that have no workspace.
    struct AllocatingModel<'a> {
        model: &'a VMISKNN,
        queries: AtomicUsize,
    }
    impl RetrievalBasedModel for AllocatingModel<'_> {
        fn k(&self) -> usize {
            self.model.k()
        }
        fn retrieve_k(&self, query: &Vec<Scored>) -> Vec<Scored> {
            self.model.retrieve_k(query)
        }
        fn retrieve_all(&self, query: &Vec<Scored>) -> Vec<Scored> {
            self.queries.fetch_add(1, Ordering::Relaxed);
            self.model.retrieve_all(query)
        }
        fn create_preaggregate(&self) -> HashMap<u64, f64> {
            self.model.create_preaggregate()
        }
        fn add_to_preaggregate<T: AsRef<Scored>>(
            &self,
            agg: &mut HashMap<u64, f64>,
            query: &Vec<Scored>,
            neighbor: &T,
        ) {
            self.model.add_to_preaggregate(agg, query, neighbor)
        }
        fn remove_from_preaggregate<T: AsRef<Scored>>(
            &self,
            agg: &mut HashMap<u64, f64>,
            query: &Vec<Scored>,
            neighbor: &T,
        ) {
            self.model.remove_from_preaggregate(agg, query, neighbor)
        }
        fn generate_from_preaggregate(
            &self,
            query: &Vec<Scored>,
            agg: &HashMap<u64, f64>,
        ) -> Vec<Scored> {
            // Independent full-sort oracle, including the original unit scores.
            let mut items: Vec<_> = agg
                .iter()
                .filter(|(id, _)| **id != query.last().unwrap().id as u64)
                .map(|(&id, &score)| Scored::new(id as u32, score))
                .collect();
            items.sort_unstable();
            items.truncate(21);
            for item in &mut items {
                item.score = 1.0;
            }
            items
        }
        fn predict(
            &self,
            query: &Vec<Scored>,
            neighbors: &Vec<Scored>,
            how_many: usize,
        ) -> Vec<Scored> {
            RetrievalBasedModel::predict(self.model, query, neighbors, how_many)
        }
    }

    #[test]
    fn full_shapley_workspace_matches_allocating_model() {
        let train = SessionDataset {
            sessions: (0..32)
                .map(|id| {
                    (
                        id,
                        (
                            (0..8).map(|pos| (id as u64 * 3 + pos) % 40).collect(),
                            id as usize,
                        ),
                    )
                })
                .collect(),
        };
        // One validation entry fixes the reduction tree across worker counts,
        // while its seven interactions exercise reuse and clearing of retrieval,
        // prediction, candidate and preaggregate storage.
        let valid = SessionDataset {
            sessions: HashMap::from([(0, (vec![99, 1, 2, 3, 4, 5, 6, 7], 0))]),
        };
        let model = VMISKNN::fit_dataset(&train, 32, 5, 1.0);
        let config = MetricConfig {
            importance_metric: MetricType::MRR,
            evaluation_metrics: vec![],
            length: 21,
            alpha: 0.8,
        };
        let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for (threshold, iterations) in [(0.0, 120), (f64::MAX, 100)] {
                let algorithm = KMcShapley::with_convergence(threshold, 120, 10, 100, 42);
                let allocating = AllocatingModel {
                    model: &model,
                    queries: AtomicUsize::new(0),
                };
                let expected = pool.install(|| {
                    algorithm.compute_importance(&allocating, &factory, &train, &valid)
                });
                let actual =
                    pool.install(|| algorithm.compute_importance(&model, &factory, &train, &valid));
                assert_eq!(
                    allocating.queries.load(Ordering::Relaxed),
                    iterations * valid.num_interactions()
                );
                for (id, value) in actual {
                    assert_eq!(
                        value.to_bits(),
                        expected[&id].to_bits(),
                        "threads={threads}, threshold={threshold}, id={id}"
                    );
                }
            }
        }
    }
}
