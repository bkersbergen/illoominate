//! Isolate validation preparation from retrieval, metrics and index construction.
#![allow(unexpected_cfgs, dead_code)]
use illoominate::importance::Dataset;
use illoominate::sessrec::types::SessionDataset;
use std::collections::HashMap;
use std::hint::black_box;

mod scalability_support;
use scalability_support::phase;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 3, "length repeats");
    let length: usize = args[1].parse().unwrap();
    let repeats: usize = args[2].parse().unwrap();
    let dataset = SessionDataset {
        sessions: HashMap::from([(0, ((0..length as u64).collect(), 0))]),
    };
    let owned = phase("owned", || {
        let mut count = 0;
        for _ in 0..repeats {
            for sequence in black_box(dataset.__get_entry__(0)).sequences {
                count += black_box(sequence.input.len() + sequence.target.len());
                black_box((sequence.input.last(), sequence.target.first()));
            }
        }
        count
    });
    let lazy = phase("lazy", || {
        let mut count = 0;
        for _ in 0..repeats {
            dataset.for_each_sequence(0, |input, target| {
                count += black_box(input.len() + target.len());
                black_box((input.last(), target.first()));
            });
        }
        count
    });
    assert_eq!(owned, length * length.saturating_sub(1) * repeats);
    assert_eq!(owned, lazy);
    println!("workload,{length},{repeats},{owned}");
}
