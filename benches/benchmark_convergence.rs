use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use illoominate::importance::mc_utils::error_dataset;
use std::collections::HashMap;

fn convergence(c: &mut Criterion) {
    let mut group = c.benchmark_group("convergence");
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for iterations in [100, 1000] {
            // Keep fixture creation outside the measured convergence check.
            let histories: HashMap<u32, Vec<f64>> = (0..2048)
                .map(|key| {
                    let values = (0..iterations)
                        .map(|i| (((i * 37 + key * 17) % 101) as f64 - 50.0) / 101.0)
                        .collect();
                    (key as u32, values)
                })
                .collect();
            group.bench_with_input(
                BenchmarkId::new(format!("threads_{threads}"), iterations),
                &histories,
                |b, histories| {
                    b.iter(|| pool.install(|| error_dataset(black_box(histories), 100)));
                },
            );
        }
    }
    group.finish();
}

criterion_group!(benches, convergence);
criterion_main!(benches);
