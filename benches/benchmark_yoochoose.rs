#![allow(unexpected_cfgs, dead_code)]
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
fn main() {
    use std::time::Instant;
    let args: Vec<_> = std::env::args().collect();
    assert!(args.len() == 9 || args.len() == 13,
        "train.tsv valid.tsv train_count valid_count iterations workers time|alloc output.bits [m k threshold seed]");
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let m = args.get(9).map_or(100, |v| v.parse::<usize>().unwrap());
    let k = args.get(10).map_or(20, |v| v.parse::<usize>().unwrap());
    let threshold = args.get(11).map_or(0., |v| v.parse::<f64>().unwrap());
    let seed = args.get(12).map_or(42, |v| v.parse::<usize>().unwrap());
    let training = args[3].parse::<usize>().unwrap();
    let validation = args[4].parse::<usize>().unwrap();
    let iterations = args[5].parse::<usize>().unwrap();
    let workers = args[6].parse::<usize>().unwrap();
    assert!(matches!(args[7].as_str(), "time" | "alloc"));
    assert_eq!(args[7] == "alloc", cfg!(yoochoose_alloc));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    pool.install(|| {
        use rayon::prelude::*;
        (0..100usize).into_par_iter().sum::<usize>()
    });
    let started = Instant::now();
    let train = load(&args[1], training, true);
    let valid = load(&args[2], validation, false);
    let load_s = started.elapsed().as_secs_f64();
    let fit = Instant::now();
    let model = VMISKNN::fit_dataset(&train.0, m, k, 1.0);
    let fit_s = fit.elapsed().as_secs_f64();
    let config = MetricConfig {
        importance_metric: MetricType::MRR,
        evaluation_metrics: vec![],
        length: 21,
        alpha: 0.8,
    };
    let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
    let algorithm = KMcShapley::with_convergence(threshold, iterations, 10, 100, seed);
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    let initial = LIVE.load(Relaxed);
    PEAK.store(initial, Relaxed);
    ACTIVE.store(args[7] == "alloc", Relaxed);
    let compute = Instant::now();
    let result = pool.install(|| algorithm.compute_importance(&model, &factory, &train, &valid));
    let compute_s = compute.elapsed().as_secs_f64();
    ACTIVE.store(false, Relaxed);
    let end_to_end_s = started.elapsed().as_secs_f64();
    let mut values: Vec<_> = result.into_iter().collect();
    values.sort_by_key(|v| v.0);
    use std::io::Write;
    let mut output = std::io::BufWriter::new(std::fs::File::create(&args[8]).unwrap());
    for (id, value) in values {
        writeln!(output, "{id} {:016x}", value.to_bits()).unwrap();
    }
    println!("{training},{validation},{iterations},{workers},{},{load_s:.6},{fit_s:.6},{compute_s:.6},{end_to_end_s:.6},{},{},{}",args[7],CALLS.load(Relaxed),BYTES.load(Relaxed),PEAK.load(Relaxed).saturating_sub(initial));
}
