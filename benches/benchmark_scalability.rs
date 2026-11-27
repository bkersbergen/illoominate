#![allow(unexpected_cfgs, dead_code)]
use illoominate::importance::{Dataset, DatasetEntry};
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

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
struct Counting;
static ACTIVE: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
fn added(bytes: usize) {
    let live = LIVE.fetch_add(bytes, Relaxed) + bytes;
    if ACTIVE.load(Relaxed) {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(bytes, Relaxed);
        PEAK.fetch_max(live, Relaxed);
    }
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            added(l.size())
        };
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            added(l.size())
        };
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = System.realloc(p, l, n);
        if !q.is_null() {
            LIVE.fetch_sub(l.size(), Relaxed);
            added(n)
        }
        q
    }
}
#[cfg(yoochoose_alloc)]
#[global_allocator]
static ALLOCATOR: Counting = Counting;

// Complete sessions are prepared by prepare_yoochoose.py. Keys and recency ranks
// are fixed outside timing so randomized maps cannot change seeded workloads.
fn load(path: &str, limit: usize, newest: bool) -> OrderedDataset {
    use std::io::{BufRead, BufReader};
    let count = BufReader::new(std::fs::File::open(path).unwrap()).lines().count();
    assert!(limit > 0 && limit <= count);
    let start = if newest { count - limit } else { 0 };
    let sessions = BufReader::new(std::fs::File::open(path).unwrap())
        .lines()
        .skip(start)
        .take(limit)
        .enumerate()
        .map(|(id, line)| {
            let line = line.unwrap();
            let mut fields = line.split('\t');
            let rank = fields.next().unwrap().parse::<usize>().unwrap();
            let items = fields
                .map(|s| s.parse::<u64>().unwrap())
                .collect::<Vec<_>>();
            assert!(items.len() >= 2);
            (id as u32, (items, rank))
        })
        .collect();
    OrderedDataset(SessionDataset { sessions }, (0..limit as u32).collect())
}

#[cfg(feature_history)]
pub use illoominate::{importance, sessrec};
#[cfg(feature_history)]
#[path = "../src/importance/mc_history.rs"]
mod mc_history;
fn phase<T>(name: &str, f: impl FnOnce() -> T) -> T {
    use std::time::Instant;
    CALLS.store(0, Relaxed); BYTES.store(0, Relaxed);
    let initial = LIVE.load(Relaxed); PEAK.store(initial, Relaxed);
    ACTIVE.store(cfg!(yoochoose_alloc), Relaxed);
    let start = Instant::now(); let value = f(); let elapsed = start.elapsed().as_secs_f64();
    ACTIVE.store(false, Relaxed);
    println!("phase,{name},{elapsed:.9},{},{},{}", CALLS.load(Relaxed), BYTES.load(Relaxed), PEAK.load(Relaxed).saturating_sub(initial));
    value
}
fn main() {
    use illoominate::importance::{mc_utils, k_mc_shapley::one_iteration_dataset};
    let a: Vec<_> = std::env::args().collect();
    assert_eq!(a.len(), 8, "train valid N V history_length output workers");
    let n: usize = a[3].parse().unwrap(); let v: usize = a[4].parse().unwrap();
    let h: usize = a[5].parse().unwrap();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(a[7].parse().unwrap()).build().unwrap();
    pool.install(|| {
        let (train, valid) = phase("load", || (load(&a[1], n, true), load(&a[2], v, false)));
        println!("workload,{n},{v},{},{}", train.num_interactions(), valid.num_interactions());
        let model = phase("index", || VMISKNN::fit_dataset(&train.0, 500, 50, 1.0));
        let config = MetricConfig { importance_metric: MetricType::MRR, evaluation_metrics: vec![], length: 21, alpha: 0.8 };
        let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
        let (random, _) = phase("initialization", || mc_utils::random_score_dataset(&model, &factory, &valid));
        let values = phase("iteration", || one_iteration_dataset(&model, &factory, &train, &valid, random, 42, 1));
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create(&a[6]).unwrap());
        for (id, value) in values.iter().enumerate() { assert!(value.is_finite()); writeln!(out, "{id} {:016x}", value.to_bits()).unwrap(); }
        // Replay measured contributions with deterministic sign/scale variation.
        // This exercises convergence cost, not a claim of independent MC samples.
        if h > 0 {
            let keys = train.collect_keys();
            #[cfg(feature_history)]
            let history = phase("history_build", || {
                let mut history = mc_history::McHistory::new(n);
                for i in 0..h { let row: Vec<_> = values.iter().map(|x| x * (1.0 + ((i * 37 % 101) as f64 - 50.0) / 101.0)).collect(); history.push(&keys, &row); }
                history
            });
            #[cfg(not(feature_history))]
            let history = phase("history_build", || {
                keys.iter().map(|&key| (key, (0..h).map(|i| values[key as usize] * (1.0 + ((i * 37 % 101) as f64 - 50.0) / 101.0)).collect::<Vec<_>>())).collect::<std::collections::HashMap<_,_>>()
            });
            for _ in 0..3 {
                let error = phase("convergence", || {
                    #[cfg(feature_history)] { history.error(100) }
                    #[cfg(not(feature_history))] { mc_utils::error_dataset(&history, 100) }
                });
                println!("error,{error:.17e}");
            }
        }
    });
}
