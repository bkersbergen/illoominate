use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use illoominate::importance::{k_loo::KLoo, Importance};
use illoominate::metrics::{product_info::ProductInfo, MetricConfig, MetricFactory, MetricType};
use illoominate::sessrec::{types::SessionDataset, vmisknn::VMISKNN};
use std::collections::HashSet;

fn loo_workspace(c: &mut Criterion) {
    let dataset = |sessions: u32, offset: u64| SessionDataset {
        sessions: (0..sessions)
            .map(|id| {
                let items = (0..8)
                    .map(|pos| (id as u64 * 7 + pos + offset) % 32)
                    .collect();
                (id, (items, id as usize))
            })
            .collect(),
    };
    let train = dataset(128, 0);
    let valid = dataset(16, 3);
    let config = MetricConfig {
        importance_metric: MetricType::MRR,
        evaluation_metrics: vec![],
        length: 21,
        alpha: 0.8,
    };
    let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
    let mut group = c.benchmark_group("loo_workspace");
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for k in [10, 50] {
            let model = VMISKNN::fit_dataset(&train, 128, k, 1.0);
            group.bench_function(BenchmarkId::new(format!("threads_{threads}"), k), |b| {
                b.iter(|| {
                    pool.install(|| {
                        KLoo::new().compute_importance(black_box(&model), &factory, &train, &valid)
                    })
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, loo_workspace);
criterion_main!(benches);
