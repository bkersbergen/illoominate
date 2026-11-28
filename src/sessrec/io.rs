use crate::sessrec::types::{Interaction, ItemId, SessionDataset, SessionId, Time};
use csv::ReaderBuilder;
use itertools::Itertools;
use polars::prelude::*;
use pyo3::PyErr;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead};

impl SessionDataset {
    pub fn new(interactions: Vec<Interaction>) -> SessionDataset {
        let sessions: HashMap<SessionId, (Vec<ItemId>, Time)> = interactions
            .into_iter()
            .map(|datapoint| {
                (
                    datapoint.session_id,
                    (datapoint.item_id, datapoint.timestamp),
                )
            })
            .into_group_map()
            .into_iter()
            .map(|(session_id, mut item_ids_with_order)| {
                item_ids_with_order.sort_by(|(item_a, time_a), (item_b, time_b)| {
                    let ordering_by_time = time_a.cmp(time_b);

                    if ordering_by_time == Ordering::Equal {
                        item_a.cmp(item_b)
                    } else {
                        ordering_by_time
                    }
                });

                let (_item_id, max_timestamp) = *item_ids_with_order.last().unwrap();
                let session_items: Vec<ItemId> = item_ids_with_order
                    .into_iter()
                    .map(|(item, _order)| item)
                    .collect();

                (session_id, (session_items, max_timestamp))
            })
            .collect();

        SessionDataset { sessions }
    }
}

fn build_session_dataset_from_grouped(
    grouped: HashMap<SessionId, Vec<(ItemId, Time)>>,
) -> SessionDataset {
    let sessions = grouped
        .into_iter()
        .map(|(session_id, mut item_ids_with_order)| {
            item_ids_with_order.sort_by(|(item_a, time_a), (item_b, time_b)| {
                let ordering_by_time = time_a.cmp(time_b);

                if ordering_by_time == Ordering::Equal {
                    item_a.cmp(item_b)
                } else {
                    ordering_by_time
                }
            });

            let (_item_id, max_timestamp) = *item_ids_with_order.last().unwrap();
            let session_items = item_ids_with_order
                .into_iter()
                .map(|(item, _)| item)
                .collect();

            (session_id, (session_items, max_timestamp))
        })
        .collect();

    SessionDataset { sessions }
}

pub fn read_data(path_to_csvfile: &str) -> Vec<Interaction> {
    let file = File::open(path_to_csvfile).expect("Unable to read input file");
    let mut line_iterator = io::BufReader::new(file).lines();
    line_iterator.next(); // skip header
    let training_data = line_iterator.filter_map(move |result| {
        if let Ok(rawline) = result {
            let parts = rawline.split_whitespace().take(3).collect::<Vec<_>>();
            let (session_id, item_id, timestamp) = (
                parts.first().unwrap().parse::<SessionId>().unwrap(),
                parts.get(1).unwrap().parse::<ItemId>().unwrap(),
                parts.get(2).unwrap().parse::<f64>().unwrap(),
            );
            Some(Interaction::new(
                session_id,
                item_id,
                timestamp.round() as Time,
            ))
        } else {
            log::debug!(
                "Error parsing line: {:?} in path_to_csvfile: {:?}",
                result,
                path_to_csvfile
            );
            None
        }
    });
    training_data.collect()
}

pub fn get_sustainable_items(df: DataFrame) -> HashSet<ItemId> {
    cast_i64_column(&df, "item_id")
        .ok()
        .and_then(|column| {
            column.i64().ok().map(|values| {
                values
                    .into_no_null_iter()
                    .filter_map(|value| value.try_into().ok())
                    .collect()
            })
        })
        .unwrap_or_default()
}

pub fn polars_to_interactions(df: DataFrame) -> Result<Vec<Interaction>, PyErr> {
    let session_id_col = cast_i64_column(&df, "session_id")?;
    let item_id_col = cast_i64_column(&df, "item_id")?;
    let timestamp_col = cast_i64_column(&df, "timestamp")?;
    let mut results = Vec::with_capacity(df.height());

    for ((session_id, item_id), timestamp) in session_id_col
        .i64()
        .map_err(|e| py_value_error(e.to_string()))?
        .into_no_null_iter()
        .zip(
            item_id_col
                .i64()
                .map_err(|e| py_value_error(e.to_string()))?
                .into_no_null_iter(),
        )
        .zip(
            timestamp_col
                .i64()
                .map_err(|e| py_value_error(e.to_string()))?
                .into_no_null_iter(),
        )
    {
        let interaction = Interaction::new(
            session_id.try_into().map_err(|_| {
                py_value_error("Expected u32-compatible values in session_id column")
            })?,
            item_id
                .try_into()
                .map_err(|_| py_value_error("Expected u64-compatible values in item_id column"))?,
            timestamp.try_into().map_err(|_| {
                py_value_error("Expected usize-compatible values in timestamp column")
            })?,
        );
        results.push(interaction);
    }

    Ok(results)
}

pub fn session_dataset_from_polars(df: &DataFrame) -> Result<SessionDataset, PyErr> {
    let session_id_col = cast_i64_column(df, "session_id")?;
    let item_id_col = cast_i64_column(df, "item_id")?;
    let timestamp_col = cast_i64_column(df, "timestamp")?;

    let mut grouped: HashMap<SessionId, Vec<(ItemId, Time)>> = HashMap::new();

    for ((session_id, item_id), timestamp) in session_id_col
        .i64()
        .map_err(|e| py_value_error(e.to_string()))?
        .into_no_null_iter()
        .zip(
            item_id_col
                .i64()
                .map_err(|e| py_value_error(e.to_string()))?
                .into_no_null_iter(),
        )
        .zip(
            timestamp_col
                .i64()
                .map_err(|e| py_value_error(e.to_string()))?
                .into_no_null_iter(),
        )
    {
        grouped
            .entry(session_id.try_into().map_err(|_| {
                py_value_error("Expected u32-compatible values in session_id column")
            })?)
            .or_default()
            .push((
                item_id.try_into().map_err(|_| {
                    py_value_error("Expected u64-compatible values in item_id column")
                })?,
                timestamp.try_into().map_err(|_| {
                    py_value_error("Expected usize-compatible values in timestamp column")
                })?,
            ));
    }

    Ok(build_session_dataset_from_grouped(grouped))
}

// Borrow strings and other scalar values from the unique dictionary. Numeric
// columns use typed keys to avoid constructing an AnyValue for every interaction.
pub(crate) enum IdentifierLookup<'a> {
    Int64(NumericIdentifiers),
    Other(HashMap<AnyValue<'a>, u32>),
}

pub(crate) enum NumericIdentifiers {
    Dense { start: i64, ids: Vec<u32> },
    Sparse(HashMap<i64, u32>),
}

impl NumericIdentifiers {
    fn get(&self, value: i64) -> Option<u32> {
        match self {
            Self::Dense { start, ids } => value
                .checked_sub(*start)
                .and_then(|offset| usize::try_from(offset).ok())
                .and_then(|offset| ids.get(offset))
                .copied()
                .filter(|id| *id != u32::MAX),
            Self::Sparse(ids) => ids.get(&value).copied(),
        }
    }
}

// Polars joins coerce compatible integer widths without materializing a new key column.
fn integer_identifier(value: &AnyValue<'_>) -> Option<i64> {
    match value {
        AnyValue::Int8(v) => Some(*v as i64),
        AnyValue::Int16(v) => Some(*v as i64),
        AnyValue::Int32(v) => Some(*v as i64),
        AnyValue::Int64(v) => Some(*v),
        AnyValue::UInt8(v) => Some(*v as i64),
        AnyValue::UInt16(v) => Some(*v as i64),
        AnyValue::UInt32(v) => Some(*v as i64),
        AnyValue::UInt64(v) => i64::try_from(*v).ok(),
        _ => None,
    }
}

impl IdentifierLookup<'_> {
    pub(crate) fn get(&self, value: &AnyValue<'_>) -> Option<u32> {
        match (self, value) {
            (Self::Int64(values), value) => integer_identifier(value).and_then(|id| values.get(id)),
            (Self::Other(values), value) if !value.is_null() => values
                .get(
                    &integer_identifier(value)
                        .map(AnyValue::Int64)
                        .unwrap_or_else(|| value.as_borrowed()),
                )
                .copied(),
            _ => None,
        }
    }
}

pub(crate) fn identifier_lookup(column: &Column) -> PolarsResult<IdentifierLookup<'_>> {
    polars_ensure!(column.len() <= u32::MAX as usize, ComputeError: "Too many identifiers to fit in u32");
    if let Ok(values) = column.i64() {
        // A bounded dense lookup is useful for integer catalogs such as OTTO;
        // At most 16 bytes per dictionary entry, comparable to a hash lookup.
        // Sparse/arbitrary identifiers never allocate by their maximum value.
        let minimum = values.min().unwrap_or(0);
        let span = values
            .max()
            .and_then(|maximum| maximum.checked_sub(minimum))
            .and_then(|span| usize::try_from(span).ok())
            .and_then(|span| span.checked_add(1));
        let lookup = if let Some(span) = span.filter(|span| *span <= column.len().saturating_mul(4))
        {
            let mut ids = vec![u32::MAX; span];
            for (id, value) in values.iter().enumerate() {
                if let Some(value) = value {
                    ids[(value - minimum) as usize] = id as u32;
                }
            }
            NumericIdentifiers::Dense {
                start: minimum,
                ids,
            }
        } else {
            NumericIdentifiers::Sparse(
                values
                    .iter()
                    .enumerate()
                    .filter_map(|(id, value)| value.map(|value| (value, id as u32)))
                    .collect(),
            )
        };
        Ok(IdentifierLookup::Int64(lookup))
    } else {
        let mut lookup = HashMap::with_capacity(column.len());
        for row in 0..column.len() {
            let value = column.as_materialized_series().get(row)?;
            if !value.is_null() {
                lookup.insert(
                    integer_identifier(&value)
                        .map(AnyValue::Int64)
                        .unwrap_or(value),
                    row as u32,
                );
            }
        }
        Ok(IdentifierLookup::Other(lookup))
    }
}

// Typed iterators cross Arrow chunks without rechunking or allocating owned strings.
fn identifier_values(column: &Column) -> Box<dyn Iterator<Item = PolarsResult<AnyValue<'_>>> + '_> {
    macro_rules! typed {
        ($method:ident, $variant:ident) => {
            if let Ok(values) = column.$method() {
                return Box::new(
                    values
                        .iter()
                        .map(|value| Ok(value.map(AnyValue::$variant).unwrap_or(AnyValue::Null))),
                );
            }
        };
    }
    typed!(str, String);
    typed!(i64, Int64);
    typed!(u64, UInt64);
    typed!(i32, Int32);
    typed!(u32, UInt32);
    let series = column.as_materialized_series();
    Box::new((0..series.len()).map(move |row| series.get(row)))
}

/// Map original identifiers while constructing sessions. Training needs only items
/// and maximum time; validation retains chronological order with mapped-item ties.
/// The dictionary order defines the same dense identifiers used by join ingestion.
pub(crate) fn original_session_dataset(
    df: &DataFrame,
    session_dictionary: &Column,
    items: &IdentifierLookup<'_>,
    chronological: bool,
) -> PolarsResult<SessionDataset> {
    let session_column = df.column("session_id")?;
    let item_column = df.column("item_id")?;
    let timestamp_column = df.column("timestamp")?.cast(&DataType::Int64)?;
    let timestamps = timestamp_column.i64()?;
    let session_ids = identifier_lookup(session_dictionary)?;
    let mut sessions: HashMap<SessionId, (Vec<ItemId>, Time)> = HashMap::new();
    let mut grouped: HashMap<SessionId, Vec<(ItemId, Time)>> = HashMap::new();
    let mut append = |session, item, timestamp: Option<i64>| -> PolarsResult<()> {
        let timestamp = timestamp.ok_or_else(
            || polars_err!(ComputeError: "Column 'timestamp' must not contain null values"),
        )?;
        let time = Time::try_from(timestamp).map_err(
            |_| polars_err!(ComputeError: "Expected usize-compatible values in timestamp column"),
        )?;
        if chronological {
            grouped
                .entry(session)
                .or_default()
                .push((item as ItemId, time));
        } else {
            let entry = sessions
                .entry(session)
                .or_insert_with(|| (Vec::new(), time));
            entry.0.push(item as ItemId);
            entry.1 = entry.1.max(time);
        }
        Ok(())
    };
    if let (
        IdentifierLookup::Int64(session_ids),
        IdentifierLookup::Int64(item_ids),
        Ok(session_values),
        Ok(item_values),
    ) = (&session_ids, items, session_column.i64(), item_column.i64())
    {
        for ((session, item), time) in session_values
            .iter()
            .zip(item_values.iter())
            .zip(timestamps.iter())
        {
            if let (Some(session), Some(item)) = (
                session.and_then(|id| session_ids.get(id)),
                item.and_then(|id| item_ids.get(id)),
            ) {
                append(session, item, time)?;
            }
        }
    } else {
        for ((session, item), time) in identifier_values(session_column)
            .zip(identifier_values(item_column))
            .zip(timestamps.iter())
        {
            // Inner joins historically discard null identifiers and unknown items.
            if let (Some(session), Some(item)) = (session_ids.get(&session?), items.get(&item?)) {
                append(session, item, time)?;
            }
        }
    }
    Ok(if chronological {
        build_session_dataset_from_grouped(grouped)
    } else {
        SessionDataset { sessions }
    })
}

pub fn dense_session_dataset_from_polars(df: &DataFrame) -> Result<SessionDataset, PyErr> {
    let session_id_col = cast_i64_column(df, "session_id")?;
    let item_id_col = cast_i64_column(df, "item_id")?;
    let timestamp_col = cast_i64_column(df, "timestamp")?;

    let mut grouped: HashMap<SessionId, Vec<(ItemId, Time)>> = HashMap::new();
    let mut session_mapping: HashMap<i64, SessionId> = HashMap::new();
    let mut next_session_id: SessionId = 0;

    for ((session_id, item_id), timestamp) in session_id_col
        .i64()
        .map_err(|e| py_value_error(e.to_string()))?
        .into_no_null_iter()
        .zip(
            item_id_col
                .i64()
                .map_err(|e| py_value_error(e.to_string()))?
                .into_no_null_iter(),
        )
        .zip(
            timestamp_col
                .i64()
                .map_err(|e| py_value_error(e.to_string()))?
                .into_no_null_iter(),
        )
    {
        let dense_session_id = match session_mapping.get(&session_id) {
            Some(&dense_id) => dense_id,
            None => {
                let dense_id = next_session_id;
                next_session_id = next_session_id
                    .checked_add(1)
                    .ok_or_else(|| py_value_error("Too many sessions to fit in u32"))?;
                session_mapping.insert(session_id, dense_id);
                dense_id
            }
        };

        grouped.entry(dense_session_id).or_default().push((
            item_id
                .try_into()
                .map_err(|_| py_value_error("Expected u64-compatible values in item_id column"))?,
            timestamp.try_into().map_err(|_| {
                py_value_error("Expected usize-compatible values in timestamp column")
            })?,
        ));
    }

    Ok(build_session_dataset_from_grouped(grouped))
}

pub fn dense_session_dataset_from_file(
    path_to_csvfile: &str,
    delimiter: u8,
) -> io::Result<SessionDataset> {
    let file = File::open(path_to_csvfile)?;
    let mut line_iterator = io::BufReader::new(file).lines();
    let separator = delimiter as char;

    line_iterator.next();

    let mut grouped: HashMap<SessionId, Vec<(ItemId, Time)>> = HashMap::new();
    let mut session_mapping: HashMap<u64, SessionId> = HashMap::new();
    let mut next_session_id: SessionId = 0;

    for line_result in line_iterator {
        let rawline = match line_result {
            Ok(rawline) => rawline,
            Err(_) => continue,
        };

        let mut parts = rawline.splitn(3, separator);
        let raw_session_id = match parts.next().and_then(|value| value.parse::<u64>().ok()) {
            Some(value) => value,
            None => continue,
        };
        let item_id = match parts.next().and_then(|value| value.parse::<ItemId>().ok()) {
            Some(value) => value,
            None => continue,
        };
        let timestamp = match parts.next().and_then(parse_time_value) {
            Some(value) => value,
            None => continue,
        };

        let dense_session_id = match session_mapping.get(&raw_session_id) {
            Some(&dense_id) => dense_id,
            None => {
                let dense_id = next_session_id;
                next_session_id = next_session_id.checked_add(1).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Too many sessions to fit in u32",
                    )
                })?;
                session_mapping.insert(raw_session_id, dense_id);
                dense_id
            }
        };

        grouped
            .entry(dense_session_id)
            .or_default()
            .push((item_id, timestamp));
    }

    Ok(build_session_dataset_from_grouped(grouped))
}

pub fn read_sustainable_products_info(path_to_csvfile: &str) -> HashSet<ItemId> {
    let file = File::open(path_to_csvfile)
        .unwrap_or_else(|_| panic!("Failed to open file: {}", path_to_csvfile));
    let mut reader = ReaderBuilder::new().delimiter(b'\t').from_reader(file);

    let mut result = HashSet::new();

    for string_record in reader.records() {
        if let Ok(record) = string_record {
            if let Some(value) = record.get(0) {
                if let Some(flag) = record.get(1) {
                    if flag == "True" {
                        if let Ok(num) = value.parse::<ItemId>() {
                            result.insert(num);
                        }
                    }
                }
            }
        }
    }
    result
}

fn cast_i64_column(df: &DataFrame, column_name: &str) -> Result<Column, PyErr> {
    let column = df
        .column(column_name)
        .map_err(|e| py_value_error(e.to_string()))?
        .cast(&DataType::Int64)
        .map_err(|e| py_value_error(e.to_string()))?;

    if column
        .i64()
        .map_err(|e| py_value_error(e.to_string()))?
        .null_count()
        > 0
    {
        return Err(py_value_error(format!(
            "Column '{column_name}' must not contain null values"
        )));
    }

    Ok(column)
}

fn parse_time_value(raw: &str) -> Option<Time> {
    raw.parse::<Time>()
        .ok()
        .or_else(|| raw.parse::<f64>().ok().map(|value| value.round() as Time))
}

fn py_value_error(message: impl ToString) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyValueError, _>(message.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_identifier_lookup_handles_sparse_and_compatible_integer_widths() {
        let frame = df!["sparse" => [i64::MIN, i64::MAX], "narrow" => [10i32, 11]].unwrap();
        let sparse = identifier_lookup(frame.column("sparse").unwrap()).unwrap();
        assert_eq!(sparse.get(&AnyValue::Int64(i64::MIN)), Some(0));
        assert_eq!(sparse.get(&AnyValue::Int64(i64::MAX)), Some(1));
        assert_eq!(sparse.get(&AnyValue::UInt64(u64::MAX)), None);
        assert_eq!(sparse.get(&AnyValue::Null), None);
        let narrow = identifier_lookup(frame.column("narrow").unwrap()).unwrap();
        assert_eq!(narrow.get(&AnyValue::Int64(10)), Some(0));
        assert_eq!(narrow.get(&AnyValue::UInt64(11)), Some(1));
        assert_eq!(narrow.get(&AnyValue::Int32(12)), None);
    }

    #[test]
    fn original_identifiers_preserve_order_predictions_and_importance() {
        use crate::importance::{k_loo::KLoo, k_mc_shapley::KMcShapley, RetrievalBasedModel};
        use crate::metrics::{product_info::ProductInfo, MetricConfig, MetricFactory, MetricType};
        use crate::sessrec::vmisknn::{Scored, VMISKNN};
        prepare_python();
        // Fixed dictionaries isolate ingestion from Polars' unspecified unique order.
        let dictionaries =
            df!["session_id" => ["b", "a", "unused"], "item_id" => ["z", "x", "y"]].unwrap();
        let frame = df!["session_id" => ["a", "b", "a", "b", "a", "b", "unused"],
            "item_id" => ["y", "x", "x", "z", "x", "y", "z"],
            "timestamp" => [3i64, 2, 3, 5, 1, 5, 0]]
        .unwrap();
        let mapped = df!["session_id" => [1i64, 0, 1, 0, 1, 0, 2],
            "item_id" => [2i64, 1, 1, 0, 1, 2, 0],
            "timestamp" => [3i64, 2, 3, 5, 1, 5, 0]]
        .unwrap();
        let items = identifier_lookup(dictionaries.column("item_id").unwrap()).unwrap();
        let sessions = dictionaries.column("session_id").unwrap();
        let chronological = original_session_dataset(&frame, sessions, &items, true).unwrap();
        let oracle = session_dataset_from_polars(&mapped).unwrap();
        assert_eq!(chronological.sessions, oracle.sessions);
        assert_eq!(chronological.sessions[&1].0, vec![1, 1, 2]);
        let train = original_session_dataset(&frame, sessions, &items, false).unwrap();
        // Preserve the same hasher/table traversal for recency ties and the same
        // training population for every permutation in both implementations.
        let mut reference = SessionDataset {
            sessions: train.sessions.clone(),
        };
        for (&id, entry) in &oracle.sessions {
            reference.sessions.insert(id, entry.clone());
        }
        let expected = VMISKNN::fit_dataset(&reference, 3, 2, 1.0);
        let actual = VMISKNN::fit_dataset_owned(train, 3, 2, 1.0);
        for ids in [vec![1], vec![2, 1], vec![0, 1, 1], vec![99]] {
            let query = ids.into_iter().map(|id| Scored::new(id, 1.0)).collect();
            assert_eq!(actual.retrieve_all(&query), expected.retrieve_all(&query));
            assert_eq!(actual.predict(&query), expected.predict(&query));
        }
        let validation = df!["session_id" => ["v", "v", "v", "v"],
            "item_id" => ["x", "unknown", "y", "z"], "timestamp" => [1i64, 2, 3, 4]]
        .unwrap();
        let valid_ids = validation.column("session_id").unwrap().unique().unwrap();
        let valid = original_session_dataset(&validation, &valid_ids, &items, true).unwrap();
        assert_eq!(
            valid.sessions.values().next().map(|entry| &entry.0),
            Some(&vec![1, 2, 0]),
            "dictionary={valid_ids:?}; dataset={valid:?}"
        );
        let config = MetricConfig {
            importance_metric: MetricType::MRR,
            evaluation_metrics: vec![],
            length: 3,
            alpha: 0.8,
        };
        let factory = MetricFactory::new(&config, ProductInfo::new(HashSet::from([0])));
        let keys = vec![0, 1, 2];
        let loo = KLoo::new();
        let shapley = KMcShapley::with_convergence(0.0, 25, 5, 10, 42);
        for (a, b) in [
            (
                loo.compute_importance_for_population(&actual, &factory, &keys, &valid),
                loo.compute_importance_for_population(&expected, &factory, &keys, &valid),
            ),
            (
                shapley.compute_importance_for_population(&actual, &factory, keys.clone(), &valid),
                shapley.compute_importance_for_population(&expected, &factory, keys, &valid),
            ),
        ] {
            for (id, value) in a {
                assert_eq!(value.to_bits(), b[&id].to_bits());
            }
        }
    }

    fn prepare_python() {
        pyo3::Python::initialize();
    }

    #[test]
    fn test_polars_to_success() {
        prepare_python();
        // Create a sample DataFrame with valid data
        let df = df![
            "session_id" => &[1, 2, 3],
            "item_id" => &[101, 102, 103],
            "timestamp" => &[1000000000, 1000000010, 1000000020]
        ]
        .expect("Failed to create DataFrame");

        // Call the polars_to function
        let result = polars_to_interactions(df);

        // Assert that the result is Ok
        assert!(result.is_ok());

        // Unwrap the result and check contents
        let interactions = result.unwrap();
        assert_eq!(interactions.len(), 3);

        assert_eq!(interactions[0].session_id, 1);
        assert_eq!(interactions[0].item_id, 101);
        assert_eq!(interactions[0].timestamp, 1000000000);

        assert_eq!(interactions[1].session_id, 2);
        assert_eq!(interactions[1].item_id, 102);
        assert_eq!(interactions[1].timestamp, 1000000010);

        assert_eq!(interactions[2].session_id, 3);
        assert_eq!(interactions[2].item_id, 103);
        assert_eq!(interactions[2].timestamp, 1000000020);
    }

    #[test]
    fn test_polars_to_missing_column() {
        prepare_python();
        // Create a DataFrame with a missing "item_id" column
        let df = df![
            "session_id" => &[1, 2, 3],
            "timestamp" => &[1000000000, 1000000010, 1000000020]
        ]
        .expect("Failed to create DataFrame");

        // Call the polars_to function
        let result = polars_to_interactions(df);

        // Assert that the result is an error
        assert!(result.is_err());

        // Optionally, check the specific error message
        let error_message = format!("{}", result.unwrap_err());
        assert!(error_message.contains("item_id"));
    }

    #[test]
    fn test_polars_to_invalid_data_type() {
        prepare_python();
        // Create a DataFrame with an invalid data type in "session_id" column
        let df = df![
            "session_id" => &["a", "b", "c"],  // invalid string type
            "item_id" => &[101, 102, 103],
            "timestamp" => &[1000000000, 1000000010, 1000000020]
        ]
        .expect("Failed to create DataFrame");

        // Call the polars_to function
        let result = polars_to_interactions(df);

        // Assert that the result is an error
        assert!(result.is_err());

        // Optionally, check the specific error message
        let error_message = format!("{}", result.unwrap_err());
        assert!(!error_message.is_empty());
    }
}
