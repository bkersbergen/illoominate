use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use illoominate::importance::mc_utils::error_dataset;
use std::collections::HashMap;

// Exercise the private history implementation without expanding the public API.
pub use illoominate::{importance, sessrec};
#[path = "../src/importance/mc_history.rs"]
mod mc_history;
use mc_history::McHistory;

fn mc_history(c: &mut Criterion) {
    let keys: Vec<u32> = (0..256).collect();
    let mut group = c.benchmark_group("mc_history");
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for iterations in [100, 1000] {
            let contributions: Vec<Vec<f64>> = (0..iterations)
                .map(|iteration| {
                    keys.iter()
                        .map(|&key| {
                            (((iteration * 37 + key as usize * 17) % 101) as f64 - 50.0) / 101.0
                        })
                        .collect()
                })
                .collect();
            for streaming in [false, true] {
                let mode = if streaming { "bounded" } else { "retained" };
                group.bench_function(
                    BenchmarkId::new(format!("{mode}_threads_{threads}"), iterations),
                    |b| {
                        b.iter(|| {
                            pool.install(|| {
                                if streaming {
                                    let mut history = McHistory::new(keys.len());
                                    for (iteration, values) in
                                        black_box(&contributions).iter().enumerate()
                                    {
                                        history.push(&keys, values);
                                        if (iteration + 1) >= 100 && (iteration + 1) % 10 == 0 {
                                            black_box(history.error(100));
                                        }
                                    }
                                    black_box(history.into_means())
                                } else {
                                    let mut history: HashMap<u32, Vec<f64>> =
                                        HashMap::with_capacity(keys.len());
                                    for (iteration, values) in
                                        black_box(&contributions).iter().enumerate()
                                    {
                                        for &key in &keys {
                                            history
                                                .entry(key)
                                                .or_default()
                                                .push(values[key as usize]);
                                        }
                                        if (iteration + 1) >= 100 && (iteration + 1) % 10 == 0 {
                                            black_box(error_dataset(&history, 100));
                                        }
                                    }
                                    black_box(
                                        history
                                            .into_iter()
                                            .map(|(key, values)| {
                                                (
                                                    key,
                                                    values.iter().sum::<f64>()
                                                        / values.len() as f64,
                                                )
                                            })
                                            .collect::<HashMap<_, _>>(),
                                    )
                                }
                            })
                        });
                    },
                );
            }
        }
    }
    group.finish();
}

criterion_group!(benches, mc_history);
criterion_main!(benches);
