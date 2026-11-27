#![allow(unexpected_cfgs, dead_code)]
pub use illoominate::{importance, sessrec};
#[cfg(cumulative_feature)]
#[path = "../src/importance/mc_history.rs"]
mod mc_history;
mod scalability_support;
use scalability_support::phase;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let h: usize = args[2].parse().unwrap();
    let every: usize = args[3].parse().unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        let keys: Vec<_> = (0..n as u32).collect();
        // Deterministic nonzero, signed samples, generated outside measurement.
        let rows: Vec<Vec<f64>> = (0..101)
            .map(|i| {
                keys.iter()
                    .map(|&key| {
                        (if key % 2 == 0 { 0.5 } else { -0.5 })
                            + (((i * 37 + key as usize * 17) % 101) as f64 - 50.0) / 1010.0
                    })
                    .collect()
            })
            .collect();
        let history = phase("history", || {
            #[cfg(cumulative_feature)]
            let mut history = mc_history::McHistory::new(n);
            #[cfg(not(cumulative_feature))]
            let mut history: std::collections::HashMap<u32, Vec<f64>> =
                std::collections::HashMap::with_capacity(n);
            for i in 0..h {
                #[cfg(cumulative_feature)]
                history.push(&keys, &rows[i % rows.len()]);
                #[cfg(not(cumulative_feature))]
                for &key in &keys {
                    history
                        .entry(key)
                        .or_default()
                        .push(rows[i % rows.len()][key as usize]);
                }
            }
            history
        });
        // Check the completed representative history independently of updates.
        // `every` specifies repeated checks, rather than a production schedule.
        let error = phase("convergence", || {
            let mut error = 0.0;
            for _ in 0..every {
                #[cfg(cumulative_feature)]
                {
                    error = std::hint::black_box(history.error(100));
                }
                #[cfg(not(cumulative_feature))]
                {
                    error =
                        std::hint::black_box(importance::mc_utils::error_dataset(&history, 100));
                }
            }
            error
        });
        println!("error,{error:.17e}");
        #[cfg(cumulative_feature)]
        let means = history.into_means();
        #[cfg(not(cumulative_feature))]
        let means: std::collections::HashMap<_, _> = history
            .into_iter()
            .map(|(key, samples)| (key, samples.iter().sum::<f64>() / samples.len() as f64))
            .collect();
        // A fixed output order enables full-vector comparison, not just checksums.
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create(&args[4]).unwrap());
        for key in keys {
            writeln!(out, "{key} {:016x}", means[&key].to_bits()).unwrap();
        }
    });
}
