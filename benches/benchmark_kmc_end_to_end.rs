use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use illoominate::importance::{k_mc_shapley::KMcShapley, Dataset, DatasetEntry, Importance};
use illoominate::metrics::{product_info::ProductInfo, MetricConfig, MetricFactory, MetricType};
use illoominate::sessrec::{types::SessionDataset, vmisknn::VMISKNN};
use std::collections::HashSet;

// SessionDataset uses a randomized HashMap. Fix key order so each revision
// evaluates identical seeded permutations and the same reduction inputs.
struct OrderedDataset(SessionDataset, Vec<u32>);

impl Dataset for OrderedDataset {
    fn collect_keys(&self) -> Vec<u32> {
        self.1.clone()
    }
    fn num_interactions(&self) -> usize {
        self.0.num_interactions()
    }
    fn __get_entry__(&self, key: u32) -> DatasetEntry {
        self.0.__get_entry__(key)
    }
    fn __get_items__(&self, key: u32) -> Vec<u32> {
        self.0.__get_items__(key)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

fn kmc_end_to_end(c: &mut Criterion) {
    let dataset = |sessions: u32, offset: u64, vocabulary: u64| SessionDataset {
        sessions: (0..sessions)
            .map(|id| {
                let items = (0..8)
                    .map(|pos| (id as u64 * 7 + pos * 3 + offset) % vocabulary)
                    .collect();
                (id, (items, id as usize))
            })
            .collect(),
    };
    let config = MetricConfig {
        importance_metric: MetricType::MRR,
        evaluation_metrics: vec![],
        length: 21,
        alpha: 0.8,
    };
    let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
    let mut group = c.benchmark_group("kmc_end_to_end");
    for (training, validation, iterations, m, vocabulary) in [
        (128, 16, 120, 128, 128),
        (512, 64, 120, 512, 128),
        (128, 16, 1000, 128, 128),
        (8192, 64, 120, 64, 4096),
        (32768, 64, 120, 64, 4096),
    ] {
        let train = OrderedDataset(dataset(training, 0, vocabulary), (0..training).collect());
        let valid = OrderedDataset(
            dataset(validation, 1, vocabulary),
            (0..validation).collect(),
        );
        let model = VMISKNN::fit_dataset(&train.0, m, 20, 1.0);
        // A zero threshold forces the same number of complete iterations.
        let algorithm = KMcShapley::with_convergence(0.0, iterations, 10, 100, 42);
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            group.bench_function(
                BenchmarkId::new(
                    format!("train_{training}_valid_{validation}_iterations_{iterations}"),
                    threads,
                ),
                |b| {
                    b.iter(|| {
                        pool.install(|| {
                            algorithm.compute_importance(
                                black_box(&model),
                                &factory,
                                &train,
                                &valid,
                            )
                        })
                    });
                },
            );
        }
    }
    group.finish();
}

criterion_group!(benches, kmc_end_to_end);
criterion_main!(benches);
