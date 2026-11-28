use std::cmp::min;
use std::collections::HashMap;

use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use crate::importance::{Dataset, Importance, RetrievalBasedModel};
use crate::metrics::MetricFactory;

pub struct KLoo {}

impl Default for KLoo {
    fn default() -> Self {
        Self::new()
    }
}

impl KLoo {
    pub fn new() -> Self {
        Self {}
    }
}

#[allow(non_snake_case)]
impl KLoo {
    /// Compute using the complete training population, including unseen neighbors.
    /// Training IDs must be unique and dense in `0..training_keys.len()`,
    /// as required by the existing importance workspace representation.
    pub fn compute_importance_for_population<
        R: RetrievalBasedModel + Send + Sync,
        D: Dataset + Sync,
    >(
        &self,
        model: &R,
        metric_factory: &MetricFactory,
        training_keys: &[u32],
        valid: &D,
    ) -> HashMap<u32, f64> {
        let qty_evaluations = valid.num_interactions();
        let qty_keys = training_keys.len();
        let num_recommendations = metric_factory.config.length;

        let contributions = valid
            .collect_keys()
            .par_iter()
            .map(|&key| {
                let mut local_contributions: Vec<f64> = vec![0.0; qty_keys];
                // Reuse storage across omissions and interactions in this entry.
                let mut loo_neighbors = Vec::new();

                let entry = valid.__get_entry__(key);
                for interaction in entry.sequences {
                    let query_session = interaction.input;
                    let actual_next_items = interaction.target;

                    let N_q = model.retrieve_all(&query_session);
                    let kp = min(model.k(), N_q.len());

                    loo_neighbors.clear();
                    loo_neighbors.extend_from_slice(&N_q[..kp]);
                    let recommended_items =
                        model.predict(&query_session, &loo_neighbors, num_recommendations);
                    let metric_binding = metric_factory.create_importance_metric();
                    let metric = metric_binding.as_ref();

                    let original_utility = metric.compute(&recommended_items, &actual_next_items);
                    let enough_neighbors = N_q.len() > model.k();
                    for leave_out_index in 0..kp {
                        let end = if enough_neighbors { kp + 1 } else { kp };
                        loo_neighbors.clear();
                        loo_neighbors.extend_from_slice(&N_q[..leave_out_index]);
                        loo_neighbors.extend_from_slice(&N_q[(leave_out_index + 1)..end]);

                        let recommended_items =
                            model.predict(&query_session, &loo_neighbors, num_recommendations);

                        let score = metric.compute(&recommended_items, &actual_next_items);

                        let training_key_id = N_q[leave_out_index].id as usize;
                        let importance = (original_utility - score) / qty_evaluations as f64;
                        local_contributions[training_key_id] += importance
                    }
                }
                local_contributions
            })
            .reduce_with(|left, right| left.into_iter().zip(right).map(|(x, y)| x + y).collect())
            .unwrap_or_else(|| vec![0.0; qty_keys]);

        let mut result = HashMap::with_capacity(contributions.len());
        for &session_id in training_keys {
            let marginal_contribution = contributions[session_id as usize];
            result
                .entry(session_id)
                .and_modify(|value| *value += marginal_contribution)
                .or_insert(marginal_contribution);
        }
        result
    }
}

#[allow(non_snake_case)]
impl Importance for KLoo {
    fn compute_importance<R: RetrievalBasedModel + Send + Sync, D: Dataset + Sync>(
        &self,
        model: &R,
        metric_factory: &MetricFactory,
        train: &D,
        valid: &D,
    ) -> HashMap<u32, f64> {
        self.compute_importance_for_population(model, metric_factory, &train.collect_keys(), valid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{product_info::ProductInfo, MetricConfig, MetricType};
    use crate::sessrec::{types::SessionDataset, vmisknn::VMISKNN};
    use std::collections::HashSet;

    #[test]
    fn consumed_training_population_preserves_loo_and_seeded_shapley() {
        use crate::importance::k_mc_shapley::KMcShapley;
        let train = SessionDataset {
            sessions: [vec![1, 2, 1, 3], vec![1, 4, 3], vec![2, 4, 5], vec![90, 91]]
                .into_iter()
                .enumerate()
                .map(|(id, items)| (id as u32, (items, 10)))
                .collect(),
        };
        let valid = SessionDataset {
            sessions: HashMap::from([(0, (vec![1, 2, 3, 4], 0))]),
        };
        let config = MetricConfig {
            importance_metric: MetricType::MRR,
            evaluation_metrics: vec![],
            length: 21,
            alpha: 0.8,
        };
        let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
        let borrowed = VMISKNN::fit_dataset(&train, 2, 2, 1.0);
        let loo = KLoo::new();
        let shapley = KMcShapley::with_convergence(0.0, 25, 5, 10, 42);
        let expected_loo = loo.compute_importance(&borrowed, &factory, &train, &valid);
        let expected_shapley = shapley.compute_importance(&borrowed, &factory, &train, &valid);
        let keys = train.collect_keys();
        let owned = VMISKNN::fit_dataset_owned(train, 2, 2, 1.0);
        let actual_loo = loo.compute_importance_for_population(&owned, &factory, &keys, &valid);
        let actual_shapley =
            shapley.compute_importance_for_population(&owned, &factory, keys, &valid);
        assert_eq!(actual_loo.len(), 4);
        assert_eq!(actual_shapley.len(), 4);
        assert_eq!(actual_loo[&3], 0.0);
        // A never-retrieved session can receive the existing random-baseline
        // adjustment when it is first in a permutation; preserve that value too.
        for id in 0..4 {
            assert_eq!(actual_loo[&id].to_bits(), expected_loo[&id].to_bits());
            assert_eq!(
                actual_shapley[&id].to_bits(),
                expected_shapley[&id].to_bits()
            );
        }
    }

    #[test]
    fn workspace_preserves_leave_one_out_utilities_bit_for_bit() {
        let train = SessionDataset {
            sessions: [vec![1, 2, 3], vec![1, 3, 4], vec![2, 4, 5], vec![1, 4, 2]]
                .into_iter()
                .enumerate()
                .map(|(id, items)| (id as u32, (items, id)))
                .collect(),
        };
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
            for k in [0, 1, 3, 4, 8] {
                let model = VMISKNN::fit_dataset(&train, 10, k, 1.0);
                // One entry keeps reduction grouping fixed; its interactions
                // exercise buffer reuse with changing and empty neighbor sets.
                let valid = SessionDataset {
                    sessions: HashMap::from([(0, (vec![99, 1, 2, 3, 4, 5], 0))]),
                };
                let mut expected = vec![0.0_f64; train.len()];
                let metric = factory.create_importance_metric();
                for sequence in valid.__get_entry__(0).sequences {
                    let neighbors = model.retrieve_all(&sequence.input);
                    let original = RetrievalBasedModel::predict(
                        &model,
                        &sequence.input,
                        &neighbors.iter().take(k).copied().collect(),
                        config.length,
                    );
                    let utility = metric.compute(&original, &sequence.target);
                    for omitted in 0..k.min(neighbors.len()) {
                        // Independent oracle: remove from a full copy, then
                        // truncate, rather than assembling two slice ranges.
                        let mut remaining = neighbors.clone();
                        remaining.remove(omitted);
                        remaining.truncate(k);
                        let prediction = RetrievalBasedModel::predict(
                            &model,
                            &sequence.input,
                            &remaining,
                            config.length,
                        );
                        expected[neighbors[omitted].id as usize] += (utility
                            - metric.compute(&prediction, &sequence.target))
                            / valid.num_interactions() as f64;
                    }
                }
                let actual = pool
                    .install(|| KLoo::new().compute_importance(&model, &factory, &train, &valid));
                for (id, value) in actual {
                    assert_eq!(
                        value.to_bits(),
                        expected[id as usize].to_bits(),
                        "k={k}, threads={threads}, session={id}"
                    );
                }
            }
        }
    }
}
