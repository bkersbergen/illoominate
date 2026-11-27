//! Isolate 100-pass random-score preparation from retrieval and prediction.
#![allow(unexpected_cfgs, dead_code)]
use illoominate::importance::{mc_utils::random_score_dataset, RetrievalBasedModel};
use illoominate::metrics::{product_info::ProductInfo, MetricConfig, MetricFactory, MetricType};
use illoominate::sessrec::{types::SessionDataset, vmisknn::Scored};
use std::collections::{HashMap, HashSet};
mod scalability_support;
use scalability_support::phase;
struct EmptyModel;
impl RetrievalBasedModel for EmptyModel {
    fn k(&self) -> usize {
        0
    }
    fn retrieve_k(&self, _: &Vec<Scored>) -> Vec<Scored> {
        Vec::new()
    }
    fn retrieve_all(&self, _: &Vec<Scored>) -> Vec<Scored> {
        unreachable!()
    }
    fn predict(&self, query: &Vec<Scored>, _: &Vec<Scored>, _: usize) -> Vec<Scored> {
        std::hint::black_box(query);
        Vec::new()
    }
    fn create_preaggregate(&self) -> HashMap<u64, f64> {
        unreachable!()
    }
    fn add_to_preaggregate<T: AsRef<Scored>>(
        &self,
        _: &mut HashMap<u64, f64>,
        _: &Vec<Scored>,
        _: &T,
    ) {
        unreachable!()
    }
    fn remove_from_preaggregate<T: AsRef<Scored>>(
        &self,
        _: &mut HashMap<u64, f64>,
        _: &Vec<Scored>,
        _: &T,
    ) {
        unreachable!()
    }
    fn generate_from_preaggregate(&self, _: &Vec<Scored>, _: &HashMap<u64, f64>) -> Vec<Scored> {
        unreachable!()
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 4, "length sessions workers");
    let length: usize = args[1].parse().unwrap();
    let sessions: usize = args[2].parse().unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args[3].parse().unwrap())
        .build()
        .unwrap();
    let data = SessionDataset {
        sessions: (0..sessions)
            .map(|id| (id as u32, ((0..length as u64).collect(), id)))
            .collect(),
    };
    let config = MetricConfig {
        importance_metric: MetricType::MRR,
        evaluation_metrics: vec![],
        length: 21,
        alpha: 0.8,
    };
    let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::new()));
    let stats = pool.install(|| {
        phase("initialization", || {
            random_score_dataset(&EmptyModel, &factory, &data)
        })
    });
    assert_eq!((stats.0.to_bits(), stats.1.to_bits()), (0, 0));
    println!(
        "workload,{length},{sessions},{},100",
        length.saturating_sub(1) * sessions
    );
}
