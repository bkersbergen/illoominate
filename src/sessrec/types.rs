use std::collections::HashMap;

use itertools::Itertools;

use crate::importance::{Dataset, DatasetEntry, Sequence};
use crate::sessrec::vmisknn::Scored;

pub type SessionId = u32;
pub type ItemId = u64;
pub type Time = usize;

#[derive(Clone, Debug)]
pub struct SessionDataset {
    pub sessions: HashMap<SessionId, (Vec<ItemId>, Time)>,
}

impl Dataset for SessionDataset {
    fn for_each_sequence(&self, key: u32, mut visitor: impl FnMut(&Vec<Scored>, &[Scored])) {
        if let Some((items, _)) = self.sessions.get(&key) {
            let scored: Vec<_> = items
                .iter()
                .map(|&id| Scored::new(id as u32, 1.0))
                .collect();
            let mut query = Vec::with_capacity(scored.len().saturating_sub(1));
            for pos in 1..scored.len() {
                query.push(scored[pos - 1]);
                visitor(&query, &scored[pos..]);
            }
        }
    }

    fn collect_keys(&self) -> Vec<u32> {
        self.sessions.keys().cloned().collect_vec()
    }

    fn num_interactions(&self) -> usize {
        self.sessions
            .iter()
            .map(|(_session_id, (items, _max_timestamp))| items.len() - 1)
            .sum()
    }

    fn __get_entry__(&self, key: u32) -> DatasetEntry {
        let mut sequences = Vec::new();
        let mut max_timestamp = 0;
        if let Some((session_items, session_max_timestamp)) = self.sessions.get(&key) {
            max_timestamp = *session_max_timestamp;
            for pos in 1..session_items.len() {
                let input = session_items[..pos]
                    .iter()
                    .map(|&id| Scored::new(id as u32, 1.0))
                    .collect_vec();
                let target = session_items[pos..]
                    .iter()
                    .map(|&id| Scored::new(id as u32, 1.0))
                    .collect_vec();
                sequences.push(Sequence { input, target })
            }
        }
        DatasetEntry {
            key,
            sequences,
            max_timestamp,
        }
    }

    fn __get_items__(&self, key: u32) -> Vec<u32> {
        if let Some((session_items, _session_max_timestamp)) = self.sessions.get(&key) {
            session_items.iter().map(|&id| id as u32).collect_vec()
        } else {
            Vec::new()
        }
    }

    fn len(&self) -> usize {
        self.sessions.keys().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_entries_preserve_prefixes_targets_and_timestamps() {
        let dataset = SessionDataset {
            sessions: HashMap::from([
                (7, (vec![4, 4, u32::MAX as u64 + 2, 9], 123)),
                (8, (vec![5], 456)),
                (9, (vec![], 789)),
            ]),
        };
        let scored = |ids: &[u32]| ids.iter().map(|&id| Scored::new(id, 1.0)).collect();
        // Adding the visitor must preserve the existing object-safe API.
        let erased: &dyn Dataset = &dataset;
        assert_eq!(erased.len(), 3);
        let expected = DatasetEntry {
            key: 7,
            max_timestamp: 123,
            sequences: vec![
                Sequence {
                    input: scored(&[4]),
                    target: scored(&[4, 1, 9]),
                },
                Sequence {
                    input: scored(&[4, 4]),
                    target: scored(&[1, 9]),
                },
                Sequence {
                    input: scored(&[4, 4, 1]),
                    target: scored(&[9]),
                },
            ],
        };
        for key in [7, 8, 9, 10] {
            let mut visited = Vec::new();
            dataset.for_each_sequence(key, |input, target| {
                visited.push(Sequence {
                    input: input.clone(),
                    target: target.to_vec(),
                });
            });
            assert_eq!(visited, dataset.__get_entry__(key).sequences);
        }
        assert_eq!(dataset.__get_entry__(7), expected);
        assert_eq!(dataset.__get_items__(7), vec![4, 4, 1, 9]);
        for (key, timestamp) in [(8, 456), (9, 789), (10, 0)] {
            assert_eq!(
                dataset.__get_entry__(key),
                DatasetEntry {
                    key,
                    sequences: vec![],
                    max_timestamp: timestamp,
                }
            );
        }
        assert_eq!(dataset.__get_items__(8), vec![5]);
        assert!(dataset.__get_items__(9).is_empty());
        assert!(dataset.__get_items__(10).is_empty());
        // Returned vectors remain owned and independent of the source dataset.
        let mut entry = dataset.__get_entry__(7);
        entry.sequences[0].target.clear();
        let mut items = dataset.__get_items__(7);
        items.clear();
        assert_eq!(dataset.__get_entry__(7), expected);
        assert_eq!(dataset.__get_items__(7), vec![4, 4, 1, 9]);
    }
}

#[derive(Clone, Debug, Ord, PartialOrd, PartialEq, Eq, Hash)]
pub struct Interaction {
    pub session_id: SessionId,
    pub item_id: ItemId,
    pub timestamp: Time,
}

impl Interaction {
    pub fn new(session_id: SessionId, item_id: ItemId, timestamp: Time) -> Self {
        Self {
            session_id,
            item_id,
            timestamp,
        }
    }
}
