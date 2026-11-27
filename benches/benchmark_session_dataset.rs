use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use illoominate::importance::Dataset;
use illoominate::sessrec::types::SessionDataset;
use std::collections::HashMap;

fn session_dataset(c: &mut Criterion) {
    let mut group = c.benchmark_group("session_dataset");
    for length in [8, 64, 256] {
        let dataset = SessionDataset {
            sessions: HashMap::from([(0, ((0..length as u64).collect(), 123))]),
        };
        group.bench_with_input(BenchmarkId::new("entry", length), &dataset, |b, dataset| {
            b.iter(|| black_box(dataset).__get_entry__(black_box(0)));
        });
        group.bench_with_input(BenchmarkId::new("items", length), &dataset, |b, dataset| {
            b.iter(|| black_box(dataset).__get_items__(black_box(0)));
        });
    }
    group.finish();
}

criterion_group!(benches, session_dataset);
criterion_main!(benches);
