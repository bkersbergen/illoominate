use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::importance::{RetrievalBasedModel, RetrievalWorkspace};
use dary_heap::OctonaryHeap;
use itertools::Itertools;

use crate::nbr::caboose::types::SimilarRow;
use crate::sessrec::types::{ItemId, SessionDataset, SessionId, Time};
use topk::TopK;

pub mod topk;

#[cfg(test)]
mod workspace_tests {
    use super::*;

    #[test]
    fn owned_constructor_reuses_items_and_preserves_index_and_predictions() {
        let train = SessionDataset {
            sessions: [
                (0, (vec![3, 1, 3, 2], 7)),
                (3, (vec![9, 3, 1], 7)),
                (8, (vec![2, 9], 1)),
            ]
            .into_iter()
            .collect(),
        };
        let allocations: HashMap<_, _> = train
            .sessions
            .iter()
            .map(|(&id, (items, _))| (id, items.as_ptr()))
            .collect();
        let expected = VMISKNN::fit_dataset(&train, 1, 2, 1.0);
        let actual = VMISKNN::fit_dataset_owned(train, 1, 2, 1.0);
        assert_eq!(
            expected.index.item_to_top_sessions_ordered,
            actual.index.item_to_top_sessions_ordered
        );
        assert_eq!(
            expected.index.session_to_max_time_stamp,
            actual.index.session_to_max_time_stamp
        );
        assert_eq!(
            expected.index.session_to_items_sorted,
            actual.index.session_to_items_sorted
        );
        for (id, allocation) in allocations {
            assert_eq!(
                actual.index.session_to_items_sorted[id as usize].as_ptr(),
                allocation
            );
        }
        for ids in [vec![1], vec![9, 3], vec![2, 2, 1], vec![99]] {
            let query = ids.into_iter().map(|id| Scored::new(id, 1.0)).collect();
            assert_eq!(actual.retrieve_all(&query), expected.retrieve_all(&query));
            assert_eq!(actual.predict(&query), expected.predict(&query));
        }
    }

    #[test]
    fn bounded_inversion_matches_stable_association_sort() {
        let sessions = SessionDataset {
            sessions: (0..160)
                .map(|id| {
                    (
                        id * 3,
                        (vec![id as u64 % 7, 2, 2, id as u64], id as usize % 5),
                    )
                })
                .collect(),
        };
        for m in [0, 1, 4, 20, 200] {
            let mut associations: HashMap<ItemId, Vec<(Time, SessionId)>> = HashMap::new();
            for (&session, (items, time)) in &sessions.sessions {
                for &item in items.iter().unique() {
                    associations.entry(item).or_default().push((*time, session));
                }
            }
            let expected: HashMap<_, _> = associations
                .into_iter()
                .map(|(item, mut values)| {
                    values.sort_by(|a, b| b.0.cmp(&a.0));
                    (
                        item,
                        values
                            .into_iter()
                            .take(m)
                            .map(|(_, session)| session)
                            .collect::<Vec<_>>(),
                    )
                })
                .collect();
            assert_eq!(create_most_recent_sessions_per_item(&sessions, m), expected);
        }
    }

    #[test]
    fn retrieval_workspace_preserves_decay_recency_ties_and_query_isolation() {
        let train = SessionDataset {
            sessions: [
                (0, (vec![1, 2], 10)),
                (1, (vec![1, 3], 20)),
                (2, (vec![2, 3], 30)),
                (3, (vec![1, 2, 3], 40)),
            ]
            .into_iter()
            .collect(),
        };
        let model = VMISKNN::fit_dataset(&train, 2, 1, 1.0);
        let mut workspace = model.retrieval_workspace();
        // Explicit heap-order expectations: repeated query items retain their
        // original positions in decay, and the two most recent sessions win.
        for (items, expected) in [
            (vec![1, 2, 1], vec![(2, 1.0), (3, 2.5)]),
            (vec![2], vec![(3, 1.0), (2, 1.0)]),
            (vec![], vec![]),
            (vec![99], vec![]),
            (vec![1], vec![(3, 1.0), (1, 1.0)]),
            (vec![3, 1], vec![(2, 0.5), (3, 1.5)]),
        ] {
            let query = items.into_iter().map(|id| Scored::new(id, 1.0)).collect();
            let expected: Vec<_> = expected
                .into_iter()
                .map(|(id, score)| Scored::new(id, score))
                .collect();
            assert_eq!(model.retrieve_all(&query), expected);
            let actual = workspace.retrieve_all(&query);
            assert_eq!(*actual, expected);
            // Consumers may reorder output; the next query must not depend on it.
            actual.reverse();
        }
    }

    #[test]
    fn reused_predictions_match_full_sort_with_ties_and_exclusions() {
        let model = VMISKNN::fit_dataset(
            &SessionDataset {
                sessions: HashMap::from([(0, (vec![1, 2], 0))]),
            },
            10,
            3,
            1.0,
        );
        let mut output = vec![Scored::new(999, -1.0); 200];
        for size in [80, 2, 0, 21, 22, 150, 1] {
            let agg: HashMap<_, _> = (0..size).map(|id| (id, (id % 7) as f64 - 3.0)).collect();
            for excluded in [0, 5, 999] {
                let query = vec![Scored::new(excluded, 1.0)];
                let mut expected: Vec<_> = agg
                    .iter()
                    .filter(|(id, _)| **id != excluded as u64)
                    .map(|(&id, &score)| Scored::new(id as u32, score))
                    .collect();
                expected.sort_unstable();
                expected.truncate(21);
                for item in &mut expected {
                    item.score = 1.0;
                }
                model.generate_from_preaggregate_into(&query, &agg, &mut output);
                assert_eq!(output, expected);
                assert_eq!(model.generate_from_preaggregate(&query, &agg), expected);
            }
        }
    }
}

#[derive(Debug)]
pub struct VMISIndex {
    pub(crate) item_to_top_sessions_ordered: HashMap<u64, Vec<u32>>,
    pub session_to_max_time_stamp: Vec<u32>,
    pub session_to_items_sorted: Vec<Vec<u64>>,
    pub session_idx_to_id: HashMap<usize, usize>,
}

pub struct VMISKNN {
    pub index: VMISIndex,
    m: usize,
    k: usize, // top-k scored historical sessions out of the 'm' historical sessions
}

#[derive(Clone, Debug, Default)]
pub struct FindNeighborsStats {
    pub prepare_ns: u64,
    pub accumulate_ns: u64,
    pub rank_ns: u64,
    pub unique_query_items: u64,
    pub similar_session_visits: u64,
}

#[derive(Clone, Debug)]
pub struct ProfiledNeighbors {
    pub neighbors: Vec<Scored>,
    pub stats: FindNeighborsStats,
}

#[derive(Eq, Debug)]
pub struct SessionTime {
    pub session_id: u32,
    pub time: u32,
}

impl SessionTime {
    pub fn new(session_id: u32, time: u32) -> Self {
        SessionTime { session_id, time }
    }
}

impl Ord for SessionTime {
    fn cmp(&self, other: &Self) -> Ordering {
        other.time.cmp(&self.time)
    }
}

impl PartialOrd for SessionTime {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for SessionTime {
    fn eq(&self, other: &Self) -> bool {
        self.session_id == other.session_id
    }
}

impl VMISKNN {
    /// Consume chronological training data, reusing each session's item allocation.
    /// Capture population keys before calling this when computing importance.
    pub fn fit_dataset_owned(
        training_dataset: SessionDataset,
        m_most_recent_sessions: usize,
        k: usize,
        _idf_weighting: f64,
    ) -> Self {
        let item_to_top_sessions_ordered =
            create_most_recent_sessions_per_item(&training_dataset, m_most_recent_sessions);
        let session_to_max_time_stamp = create_session_to_max_time_stamp(&training_dataset);
        let mut session_to_items_sorted = vec![Vec::new(); session_to_max_time_stamp.len()];
        for (session, (mut items, _)) in training_dataset.sessions {
            items.sort_unstable();
            items.dedup();
            session_to_items_sorted[session as usize] = items;
        }
        Self {
            index: VMISIndex {
                item_to_top_sessions_ordered,
                session_to_max_time_stamp,
                session_to_items_sorted,
                session_idx_to_id: HashMap::new(),
            },
            m: m_most_recent_sessions,
            k,
        }
    }

    pub fn fit_dataset(
        training_dataset: &SessionDataset,
        m_most_recent_sessions: usize,
        k: usize,
        _idf_weighting: f64,
    ) -> Self {
        let item_to_top_sessions_ordered =
            create_most_recent_sessions_per_item(training_dataset, m_most_recent_sessions);
        let session_to_max_time_stamp = create_session_to_max_time_stamp(training_dataset);
        let session_to_items_sorted = create_session_to_items(training_dataset);
        VMISKNN {
            index: VMISIndex {
                item_to_top_sessions_ordered,
                session_to_max_time_stamp,
                session_to_items_sorted,
                session_idx_to_id: HashMap::new(),
            },
            m: m_most_recent_sessions,
            k,
        }
    }

    pub fn predict_for<T>(
        &self,
        session: &Vec<Scored>,
        neighbors: &[T],
        how_many: usize,
    ) -> Vec<Scored>
    where
        T: AsRef<Scored>,
    {
        let mut contributions: Vec<(u64, f64)> = Vec::with_capacity(neighbors.len() * 8);

        for ss in neighbors.iter() {
            let scored_session = ss.as_ref();
            let training_item_ids: &[u64] = self.index.items_for_session(&scored_session.id);

            let Some(first_match_pos) = first_match_position(session, training_item_ids) else {
                continue;
            };
            let session_weight = linear_score(first_match_pos);
            if session_weight <= 0.0 {
                continue;
            }
            let weighted_score = session_weight * scored_session.score;

            for item_id in training_item_ids.iter() {
                contributions.push((*item_id, weighted_score));
            }
        }

        top_scored_items_from_contributions(
            contributions,
            how_many,
            session.last().unwrap().id as ItemId,
        )
    }

    // Function to predict based on given session data
    pub fn predict(&self, session: &Vec<Scored>) -> Vec<Scored> {
        let neighbors = self.index.find_neighbors(session, self.k, self.m);
        self.predict_for(session, &neighbors, 21)
    }
}

impl RetrievalBasedModel for VMISKNN {
    fn k(&self) -> usize {
        self.k
    }

    fn retrieve_k(&self, query_session: &Vec<Scored>) -> Vec<Scored> {
        self.index.find_neighbors(query_session, self.k, self.m)
    }

    fn retrieve_all(&self, query_session: &Vec<Scored>) -> Vec<Scored> {
        self.index.find_neighbors(query_session, self.m, self.m)
    }

    fn retrieval_workspace(&self) -> impl RetrievalWorkspace {
        VMISRetrieval {
            index: &self.index,
            m: self.m,
            storage: NeighborStorage::new(self.m, self.m),
        }
    }

    // fn generate<T: AsRef<Scored>>(&self, session: &Vec<Scored>, neighbors: &[T]) -> Vec<Scored> {
    //     self.predict_for(session, neighbors, 21)
    // }

    fn create_preaggregate(&self) -> HashMap<u64, f64> {
        HashMap::with_capacity(1000)
    }

    fn reset_preaggregate(&self, agg: &mut HashMap<u64, f64>) {
        agg.clear();
    }

    fn add_to_preaggregate<T: AsRef<Scored>>(
        &self,
        agg: &mut HashMap<u64, f64>,
        query_session: &Vec<Scored>,
        neighbor: &T,
    ) {
        let scored_session = neighbor.as_ref();
        let training_item_ids: &[u64] = self.index.items_for_session(&scored_session.id);

        let Some(first_match_pos) = first_match_position(query_session, training_item_ids) else {
            return;
        };
        let session_weight = linear_score(first_match_pos);
        if session_weight <= 0.0 {
            return;
        }
        let weighted_score = session_weight * scored_session.score;

        for item_id in training_item_ids.iter() {
            *agg.entry(*item_id).or_insert(0.0) += weighted_score;
        }
    }

    fn remove_from_preaggregate<T: AsRef<Scored>>(
        &self,
        agg: &mut HashMap<u64, f64>,
        query_session: &Vec<Scored>,
        neighbor: &T,
    ) {
        let scored_session = neighbor.as_ref();
        let training_item_ids: &[u64] = self.index.items_for_session(&scored_session.id);

        let Some(first_match_pos) = first_match_position(query_session, training_item_ids) else {
            return;
        };
        let session_weight = linear_score(first_match_pos);
        if session_weight <= 0.0 {
            return;
        }
        let weighted_score = session_weight * scored_session.score;

        for item_id in training_item_ids.iter() {
            *agg.entry(*item_id).or_insert(0.0) -= weighted_score;
        }
    }

    fn generate_from_preaggregate(
        &self,
        query_session: &Vec<Scored>,
        agg: &HashMap<u64, f64>,
    ) -> Vec<Scored> {
        let mut output = Vec::new();
        self.generate_from_preaggregate_into(query_session, agg, &mut output);
        output
    }

    fn generate_from_preaggregate_into(
        &self,
        query_session: &Vec<Scored>,
        agg: &HashMap<u64, f64>,
        output: &mut Vec<Scored>,
    ) {
        let most_recent_item = *query_session.last().unwrap();
        collect_top_scored_items_into(agg.iter(), 21, most_recent_item.id as u64, output);
        for item in output {
            item.score = 1.0;
        }
    }

    fn predict(
        &self,
        query: &Vec<Scored>,
        neighbors: &Vec<Scored>,
        how_many: usize,
    ) -> Vec<Scored> {
        self.predict_for(query, neighbors, how_many)
    }
}

// TODO this should go to types
#[derive(PartialEq, Debug, Clone, Copy)]
pub struct Scored {
    pub id: u32,
    pub score: f64,
}

impl Scored {
    pub fn new(id: u32, score: f64) -> Self {
        Scored { id, score }
    }
}

impl From<&SimilarRow> for Scored {
    fn from(row: &SimilarRow) -> Self {
        Scored {
            id: row.row,
            score: row.similarity as f64,
        }
    }
}

impl AsRef<Scored> for Scored {
    fn as_ref(&self) -> &Scored {
        self
    }
}

impl Eq for Scored {}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        match self.score.partial_cmp(&other.score) {
            Some(Ordering::Less) => Ordering::Greater,
            Some(Ordering::Greater) => Ordering::Less,
            //_ => Ordering::Equal,
            _ => self.id.cmp(&other.id),
        }
    }
}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub fn linear_score(pos: usize) -> f64 {
    if pos < 10 {
        1.0 - (0.1 * pos as f64)
    } else {
        0.0
    }
}

pub trait SimilarityComputationNew {
    fn items_for_session(&self, session_idx: &u32) -> &[u64];

    /// find neighboring sessions for the given evolving_session.
    /// param m select the 'm' most recent historical sessions
    /// param k defines the top 'k' scored historical sessions out of the 'm' historical sessions.
    fn find_neighbors(&self, evolving_session: &Vec<Scored>, k: usize, m: usize) -> Vec<Scored>;
}

impl SimilarityComputationNew for VMISIndex {
    fn items_for_session(&self, session: &u32) -> &[u64] {
        &self.session_to_items_sorted[*session as usize]
    }

    fn find_neighbors(&self, evolving_session: &Vec<Scored>, k: usize, m: usize) -> Vec<Scored> {
        find_neighbors_internal(self, evolving_session, k, m, None)
    }
}

pub fn profile_find_neighbors(
    index: &VMISIndex,
    evolving_session: &Vec<Scored>,
    k: usize,
    m: usize,
) -> ProfiledNeighbors {
    let mut stats = FindNeighborsStats::default();
    let neighbors = find_neighbors_internal(index, evolving_session, k, m, Some(&mut stats));
    ProfiledNeighbors { neighbors, stats }
}

struct NeighborStorage {
    seen_items: HashSet<u64>,
    heap_timestamps: OctonaryHeap<SessionTime>,
    session_similarities: HashMap<u32, f64>,
    similarity_entries: Vec<(u32, f64)>,
    topk: TopK,
    neighbors: Vec<Scored>,
}

impl NeighborStorage {
    fn new(k: usize, m: usize) -> Self {
        Self {
            seen_items: HashSet::new(),
            heap_timestamps: OctonaryHeap::with_capacity(m),
            session_similarities: HashMap::with_capacity(m),
            similarity_entries: Vec::with_capacity(m),
            topk: TopK::new(k),
            neighbors: Vec::with_capacity(k),
        }
    }
}

struct VMISRetrieval<'a> {
    index: &'a VMISIndex,
    m: usize,
    storage: NeighborStorage,
}

impl RetrievalWorkspace for VMISRetrieval<'_> {
    fn retrieve_all(&mut self, query: &Vec<Scored>) -> &mut Vec<Scored> {
        find_neighbors_into(self.index, query, self.m, &mut self.storage, None);
        &mut self.storage.neighbors
    }
}

fn find_neighbors_internal(
    index: &VMISIndex,
    evolving_session: &Vec<Scored>,
    k: usize,
    m: usize,
    stats: Option<&mut FindNeighborsStats>,
) -> Vec<Scored> {
    let mut storage = NeighborStorage::new(k, m);
    find_neighbors_into(index, evolving_session, m, &mut storage, stats);
    storage.neighbors
}

fn find_neighbors_into(
    index: &VMISIndex,
    evolving_session: &Vec<Scored>,
    m: usize,
    storage: &mut NeighborStorage,
    stats: Option<&mut FindNeighborsStats>,
) {
    let NeighborStorage {
        seen_items,
        heap_timestamps,
        session_similarities,
        similarity_entries,
        topk,
        neighbors,
    } = storage;
    let prepare_started = std::time::Instant::now();
    let len_evolving_session = evolving_session.len();
    seen_items.clear();
    seen_items.extend(evolving_session.iter().map(|item| item.id as u64));
    let qty_unique_session_items = seen_items.len();
    seen_items.clear();
    let prepare_ns = prepare_started.elapsed().as_nanos() as u64;

    let accumulate_started = std::time::Instant::now();
    heap_timestamps.clear();
    session_similarities.clear();
    let mut similar_session_visits = 0u64;

    for (pos, id_score) in evolving_session.iter().rev().enumerate() {
        let item_id = id_score.id as u64;
        if !seen_items.insert(item_id) {
            continue;
        }

        if let Some(similar_sessions) = index.item_to_top_sessions_ordered.get(&item_id) {
            let decay_factor =
                (len_evolving_session - pos) as f64 / qty_unique_session_items as f64;
            'session_loop: for session_id in similar_sessions {
                similar_session_visits += 1;
                match session_similarities.get_mut(session_id) {
                    Some(similarity) => *similarity += decay_factor,
                    None => {
                        let session_time_stamp =
                            index.session_to_max_time_stamp[*session_id as usize];
                        if session_similarities.len() < m {
                            session_similarities.insert(*session_id, decay_factor);
                            heap_timestamps.push(SessionTime::new(*session_id, session_time_stamp));
                        } else {
                            let mut bottom = heap_timestamps.peek_mut().unwrap();
                            if session_time_stamp > bottom.time {
                                session_similarities.remove_entry(&bottom.session_id);
                                session_similarities.insert(*session_id, decay_factor);
                                *bottom = SessionTime::new(*session_id, session_time_stamp);
                            } else {
                                break 'session_loop;
                            }
                        }
                    }
                }
            }
        }
    }
    let accumulate_ns = accumulate_started.elapsed().as_nanos() as u64;

    let rank_started = std::time::Instant::now();
    topk.clear();
    similarity_entries.clear();
    similarity_entries.extend(session_similarities.iter().map(|(&id, &score)| (id, score)));
    similarity_entries.sort_unstable_by_key(|(session_id, _)| *session_id);
    for &(session_id, score) in similarity_entries.iter() {
        topk.add(
            Scored::new(session_id, score),
            &index.session_to_max_time_stamp,
        );
    }
    neighbors.clear();
    neighbors.extend(topk.iter().copied());
    let rank_ns = rank_started.elapsed().as_nanos() as u64;

    if let Some(stats) = stats {
        stats.prepare_ns = prepare_ns;
        stats.accumulate_ns = accumulate_ns;
        stats.rank_ns = rank_ns;
        stats.unique_query_items = qty_unique_session_items as u64;
        stats.similar_session_visits = similar_session_visits;
    }
}

fn create_session_to_items(sessions: &SessionDataset) -> Vec<Vec<u64>> {
    let max_session_id: usize = *sessions.sessions.keys().max().unwrap_or(&0) as usize;
    let mut result: Vec<Vec<u64>> = vec![vec![]; max_session_id + 1];

    for (&session_id, (items, _timestamp)) in sessions.sessions.iter() {
        let mut items: Vec<u64> = items
            .iter()
            .cloned()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        items.sort_unstable();
        result[session_id as usize] = items;
    }
    result
}

fn create_session_to_max_time_stamp(sessions: &SessionDataset) -> Vec<u32> {
    let max_session_id: usize = *sessions.sessions.keys().max().unwrap() as usize;
    let mut result = vec![0; max_session_id + 1];

    for (&session_id, (_items, timestamp)) in sessions.sessions.iter() {
        result[session_id as usize] = *timestamp as u32
    }
    result
}

fn first_match_position(query_session: &[Scored], training_item_ids: &[u64]) -> Option<usize> {
    query_session
        .iter()
        .rev()
        .take(9)
        .position(|item_id| training_item_ids.contains(&(item_id.id as u64)))
        .map(|index| index + 1)
}

fn collect_top_scored_items_into<'a>(
    item_scores: impl Iterator<Item = (&'a u64, &'a f64)>,
    how_many: usize,
    excluded_item_id: u64,
    top_items: &mut Vec<Scored>,
) {
    top_items.clear();
    if how_many == 0 {
        return;
    }

    top_items.extend(
        item_scores
            .filter(|(item_id, _)| **item_id != excluded_item_id)
            .map(|(&item_id, &score)| Scored::new(item_id as u32, score)),
    );

    if top_items.len() > how_many {
        top_items.select_nth_unstable(how_many);
        top_items.truncate(how_many);
    }

    top_items.sort_unstable();
    top_items.truncate(how_many);
}

fn top_scored_items_from_contributions(
    mut contributions: Vec<(u64, f64)>,
    how_many: usize,
    excluded_item_id: u64,
) -> Vec<Scored> {
    if how_many == 0 || contributions.is_empty() {
        return Vec::new();
    }

    contributions.sort_unstable_by_key(|(item_id, _)| *item_id);

    let mut aggregated_scores: Vec<Scored> = Vec::with_capacity(contributions.len());
    let mut contributions_iter = contributions.into_iter();

    if let Some((mut current_item, mut current_score)) = contributions_iter.next() {
        for (item_id, score) in contributions_iter {
            if item_id == current_item {
                current_score += score;
            } else {
                if current_item != excluded_item_id {
                    aggregated_scores.push(Scored::new(current_item as u32, current_score));
                }
                current_item = item_id;
                current_score = score;
            }
        }

        if current_item != excluded_item_id {
            aggregated_scores.push(Scored::new(current_item as u32, current_score));
        }
    }

    if aggregated_scores.len() > how_many {
        aggregated_scores.select_nth_unstable(how_many);
        aggregated_scores.truncate(how_many);
    }

    aggregated_scores.sort_unstable();
    aggregated_scores.truncate(how_many);
    aggregated_scores
}

pub fn create_most_recent_sessions_per_item(
    sessions: &SessionDataset,
    m: usize,
) -> HashMap<ItemId, Vec<SessionId>> {
    // Stable sorting preserves HashMap traversal order for equal timestamps,
    // exactly as the former per-item stable sorts did. Sorting complete sessions
    // needs O(S) temporary entries instead of O(E) item-session associations.
    let mut recent: Vec<_> = sessions.sessions.iter().collect();
    recent.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    let mut result: HashMap<ItemId, Vec<SessionId>> = HashMap::new();
    for (session_id, (item_ids, _)) in recent {
        for &item_id in item_ids.iter().unique() {
            let retained = result.entry(item_id).or_default();
            if retained.len() < m {
                retained.push(*session_id);
            }
        }
    }
    result
}
