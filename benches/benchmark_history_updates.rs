#![allow(unexpected_cfgs, dead_code)]
pub use illoominate::{importance, sessrec};
#[path = "../src/importance/mc_history.rs"]
mod mc_history;
mod scalability_support;
use scalability_support::phase;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let h: usize = args[2].parse().unwrap();
    let every: usize = args[3].parse().unwrap();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        let keys: Vec<_> = (0..n as u32).collect();
        // Deterministic nonzero, signed samples, generated outside measurement.
        let rows: Vec<Vec<f64>> = (0..101).map(|i| keys.iter().map(|&key|
            (if key % 2 == 0 { 0.5 } else { -0.5 }) +
            (((i * 37 + key as usize * 17) % 101) as f64 - 50.0) / 1010.0
        ).collect()).collect();
        let mut history = mc_history::McHistory::new(n);
        let mut update_seconds = 0.0;
        let mut check_seconds = 0.0;
        let history = phase("combined", || {
            for i in 0..h {
                let start = std::time::Instant::now();
                history.push(&keys, &rows[i % rows.len()]);
                update_seconds += start.elapsed().as_secs_f64();
                if i + 1 >= 100 && (i + 1) % every == 0 {
                    let start = std::time::Instant::now();
                    std::hint::black_box(history.error(100));
                    check_seconds += start.elapsed().as_secs_f64();
                }
            }
            history
        });
        println!("components,{update_seconds:.9},{check_seconds:.9}");
        println!("error,{:.17e}", history.error(100));
        let means = history.into_means();
        // A fixed output order enables full-vector comparison, not just checksums.
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create(&args[4]).unwrap());
        for key in keys { writeln!(out, "{key} {:016x}", means[&key].to_bits()).unwrap(); }
    });
}
