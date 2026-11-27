#![allow(unexpected_cfgs, dead_code)]
use illoominate::importance::{Dataset, DatasetEntry};
use illoominate::metrics::{product_info::ProductInfo, MetricConfig, MetricFactory, MetricType};
use illoominate::sessrec::{types::SessionDataset, vmisknn::VMISKNN};
use std::collections::HashSet;

// SessionDataset uses a randomized HashMap. Fix key order so each revision
// evaluates identical seeded permutations and the same reduction inputs.
struct OrderedDataset(SessionDataset, Vec<u32>);

impl Dataset for OrderedDataset {
    #[cfg(cumulative_feature)]
    fn for_each_sequence(
        &self,
        key: u32,
        visitor: impl FnMut(
            &Vec<illoominate::sessrec::vmisknn::Scored>,
            &[illoominate::sessrec::vmisknn::Scored],
        ),
    ) {
        self.0.for_each_sequence(key, visitor);
    }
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

// Complete sessions are prepared by prepare_yoochoose.py. Keys and recency ranks
// are fixed outside timing so randomized maps cannot change seeded workloads.
fn load(path: &str, limit: usize, newest: bool) -> OrderedDataset {
    use std::io::{BufRead, BufReader};
    let count = BufReader::new(std::fs::File::open(path).unwrap())
        .lines()
        .count();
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

mod scalability_support;
use scalability_support::phase;
fn main() {
    use illoominate::importance::{k_mc_shapley::one_iteration_dataset, mc_utils};
    let a: Vec<_> = std::env::args().collect();
    assert_eq!(a.len(), 7, "train valid N V workers output");
    let n: usize = a[3].parse().unwrap();
    let v: usize = a[4].parse().unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(a[5].parse().unwrap())
        .build()
        .unwrap();
    pool.install(|| {
        let (train, valid) = phase("load", || (load(&a[1], n, true), load(&a[2], v, false)));
        let train_items: HashSet<_> = train
            .0
            .sessions
            .values()
            .flat_map(|(items, _)| items.iter().copied())
            .collect();
        let valid_items: HashSet<_> = valid
            .0
            .sessions
            .values()
            .flat_map(|(items, _)| items.iter().copied())
            .collect();
        println!(
            "workload,{n},{v},{},{},{},{}",
            train.num_interactions(),
            valid.num_interactions(),
            train_items.len(),
            valid_items.len()
        );
        drop(train_items);
        drop(valid_items);
        let prepared = phase("preparation", || {
            let mut count = 0usize;
            for key in valid.collect_keys() {
                #[cfg(cumulative_feature)]
                valid.for_each_sequence(key, |input, target| {
                    count += std::hint::black_box(input.len() + target.len());
                    std::hint::black_box((input.last(), target.first()));
                });
                #[cfg(not(cumulative_feature))]
                for sequence in std::hint::black_box(valid.__get_entry__(key)).sequences {
                    count += std::hint::black_box(sequence.input.len() + sequence.target.len());
                    std::hint::black_box((sequence.input.last(), sequence.target.first()));
                }
            }
            count
        });
        println!("prepared,{prepared}");
        let model = phase("index", || VMISKNN::fit_dataset(&train.0, 500, 50, 1.0));
        let config = MetricConfig {
            importance_metric: MetricType::MRR,
            evaluation_metrics: vec![],
            length: 21,
            alpha: 0.8,
        };
        let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
        let (random, _) = phase("initialization", || {
            mc_utils::random_score_dataset(&model, &factory, &valid)
        });
        let values = phase("iteration", || {
            one_iteration_dataset(&model, &factory, &train, &valid, random, 42, 1)
        });
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create(&a[6]).unwrap());
        for (id, value) in values.iter().enumerate() {
            assert!(value.is_finite());
            writeln!(out, "{id} {:016x}", value.to_bits()).unwrap();
        }
    });
}
