"""Input conversion contracts; run against the installed wheel with unittest."""
import unittest

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
from polars.testing import assert_frame_equal

import illoominate as il


class IngestionTests(unittest.TestCase):
    def test_conversion_matches_dataframe_path_and_preserves_inputs(self):
        frames = [
            pd.DataFrame({"id": [1, 2, 3], "value": [2.5, float("nan"), 1.0]}),
            pd.DataFrame({"id": ["a", "b", "a"], "value": [1, 2, 3]}),
            pd.DataFrame({"id": pd.Categorical(["b", "a", "b"]), "value": [1, 2, 3]}),
            pd.DataFrame({"id": pd.Series([1, None, 3], dtype="Int64"), "value": [1, 2, 3]}),
            pd.DataFrame({"id": pd.date_range("2020-01-01", periods=3), "value": [1, 2, 3]}),
            pd.DataFrame({"id": pd.Series([], dtype="int64"), "value": pd.Series([], dtype="str")}),
            pd.DataFrame({"id": np.arange(12), "value": np.arange(12)})[::2],
        ]
        for frame in frames:
            with self.subTest(dtypes=str(frame.dtypes)):
                before = frame.copy(deep=True)
                columns = ["value", "id"]
                expected = pl.DataFrame(frame.loc[:, columns])
                actual = il._as_polars(frame, columns)
                assert_frame_equal(actual, expected)
                pd.testing.assert_frame_equal(frame, before)

    def test_functional_apis_preserve_external_ids_and_inputs(self):
        train = pd.DataFrame({"session_id": ["a"] * 3 + ["b"] * 3 + ["unseen"] * 2,
                              "item_id": ["x", "y", "z", "x", "z", "y", "q", "r"],
                              "timestamp": [1, 1, 2, 3, 4, 5, 6, 7]})
        valid = pd.DataFrame({"session_id": ["v"] * 4, "item_id": ["x", "unknown", "y", "z"],
                              "timestamp": [8, 9, 10, 11]})
        params = dict(m=3, k=2)
        mc = dict(max_iterations=3, min_iterations=3, convergence_check_every=1, seed=42)
        for model in ("vmis", "tifu"):
            if model == "tifu":
                train = train.rename(columns={"session_id": "user_id"})
                valid = valid.rename(columns={"session_id": "user_id"})
                valid["user_id"] = "a"
                train["basket_id"] = ["b1", "b1", "b2", "b3", "b3", "b4", "b5", "b5"]
                valid["basket_id"] = "next"
                params.update(r_b=0.8, r_g=0.7, alpha=0.5)
            before_train, before_valid = train.copy(deep=True), valid.copy(deep=True)
            for function in (il.data_loo_values, il.data_shapley_values):
                options = {"mc_convergence_params": mc} if function is il.data_shapley_values else {}
                result = function(train, valid, model, "mrr@3", params, **options)
                id_column = "session_id" if model == "vmis" else "user_id"
                self.assertEqual(set(result[id_column]), {"a", "b", "unseen"})
                self.assertTrue(np.isfinite(result.score).all())
                pd.testing.assert_frame_equal(train, before_train)
                pd.testing.assert_frame_equal(valid, before_valid)

    def test_original_identifier_types_and_result_schema(self):
        constructors = [
            lambda values: pd.Series(values, dtype="int64"),
            lambda values: pd.Series(values, dtype="int32"),
            lambda values: pd.Series([-(2**62) if v % 2 else 2**62 for v in values], dtype="int64"),
            lambda values: pd.Series(values, dtype="uint64") + 2**63,
            lambda values: pd.Series(values, dtype="float64") + 0.25,
            lambda values: pd.Series([f"external-{value}" for value in values]),
            lambda values: pd.Series(pd.Categorical(values)),
            lambda values: pd.to_datetime(pd.Series(values), unit="D"),
            lambda values: pd.Series(values, dtype="Int64"),
        ]
        params = dict(m=3, k=2)
        for construct in constructors:
            train = pd.DataFrame({"session_id": construct([1, 1, 1, 2, 2, 2]),
                                  "item_id": construct([10, 11, 12, 10, 12, 11]),
                                  "timestamp": [1, 2, 3, 4, 5, 6]})
            valid = pd.DataFrame({"session_id": construct([3, 3, 3, 3]),
                                  "item_id": construct([10, 99, 11, 12]),
                                  "timestamp": [7, 8, 9, 10]})
            sustainable = pd.DataFrame({"item_id": construct([11, 99])})
            before = [frame.copy(deep=True) for frame in (train, valid, sustainable)]
            with self.subTest(dtype=str(train.session_id.dtype)):
                result = il.data_loo_values(train, valid, "vmis", "mrr@3", params, sustainable)
                self.assertEqual(list(result.columns), ["score", "session_id"])
                self.assertEqual(result.session_id.dtype, train.session_id.dtype)
                self.assertEqual(set(result.session_id), set(train.session_id))
                self.assertTrue(np.isfinite(result.score).all())
                for frame, original in zip((train, valid, sustainable), before):
                    pd.testing.assert_frame_equal(frame, original)

    def test_public_numeric_entrypoints_and_compatible_integer_widths(self):
        train = pl.DataFrame({"session_id": [0, 0, 1, 1], "item_id": [0, 1, 1, 0],
                              "timestamp": [1, 2, 3, 4]})
        valid = pl.DataFrame({"session_id": [0, 0], "item_id": [0, 1], "timestamp": [5, 6]})
        sustainable = pl.DataFrame({"item_id": [1]})
        params = dict(m=2, k=2)
        mc = dict(max_iterations=2, min_iterations=2, convergence_check_every=1, seed=42)
        for function in (il.data_loo_polars, il.data_shapley_polars, il.train_and_evaluate_polars):
            options = {"mc_convergence_params": mc} if function is il.data_shapley_polars else {}
            result = function(train, valid, "vmis", "mrr@3", params, sustainable, **options)
            self.assertGreater(result.height, 0)
        pandas_train, pandas_valid = train.to_pandas(), valid.to_pandas()
        expected = il.data_loo_values(pandas_train, pandas_valid, "vmis", "mrr@3", params)
        pandas_valid["item_id"] = pandas_valid.item_id.astype("int32")
        actual = il.data_loo_values(pandas_train, pandas_valid, "vmis", "mrr@3", params)
        pd.testing.assert_frame_equal(actual.sort_values("session_id").reset_index(drop=True),
                                      expected.sort_values("session_id").reset_index(drop=True))

    def test_arrow_chunked_identifiers_and_output_dtypes(self):
        def column(values, dtype, split):
            chunks = [pa.array(values[:split], type=dtype), pa.array(values[split:], type=dtype)]
            return pd.Series(pa.chunked_array(chunks), dtype=pd.ArrowDtype(dtype))

        for session_type in (pa.string(), pa.int64(), pa.uint64()):
            for dictionary in (False, True):
                def sessions(values):
                    if pa.types.is_string(session_type):
                        values = [f"session-{v}" for v in values]
                    elif pa.types.is_unsigned_integer(session_type):
                        values = [2**63 + v for v in values]
                    result = column(values, session_type, 2)
                    if dictionary and pa.types.is_string(session_type):
                        encoded = result.array.__arrow_array__().dictionary_encode()
                        result = pd.Series(encoded, dtype=pd.ArrowDtype(encoded.type))
                    return result
                train = pd.DataFrame({"session_id": sessions([1, 1, 1, 2, 2, 2]),
                                      "item_id": column([2**63+1, 2**63+2, 2**63+3,
                                                         2**63+1, 2**63+3, 2**63+2], pa.uint64(), 3),
                                      "timestamp": column([1, 1, 2, 3, 4, 5], pa.int64(), 4)})
                valid = pd.DataFrame({"session_id": sessions([3, 3, 3, 3]),
                                      "item_id": column([2**63+1, 2**63+99, 2**63+2, 2**63+3], pa.uint64(), 1),
                                      "timestamp": column([6, 7, 8, 9], pa.int64(), 2)})
                sustainable = pd.DataFrame({"item_id": column([2**63+2, 2**63+99], pa.uint64(), 1)})
                before = [frame.copy(deep=True) for frame in (train, valid, sustainable)]
                with self.subTest(session_type=session_type, dictionary=dictionary):
                    converted = il._as_polars(train, list(train.columns))
                    for name in ("item_id", "timestamp"):
                        source = train[name].array.__arrow_array__()
                        self.assertEqual(converted[name].n_chunks(), source.num_chunks)
                        for actual, expected in zip(converted[name].get_chunks(), source.chunks):
                            self.assertEqual(actual.to_arrow().buffers()[1].address,
                                             expected.buffers()[1].address)
                    for function in (il.data_loo_values, il.data_shapley_values):
                        options = ({"mc_convergence_params": dict(max_iterations=2, min_iterations=2,
                                    convergence_check_every=1, seed=42)}
                                   if function is il.data_shapley_values else {})
                        result = function(train, valid, "vmis", "mrr@3",
                                          dict(m=3, k=2), sustainable, **options)
                        self.assertEqual(result.session_id.dtype, train.session_id.dtype)
                        self.assertEqual(set(result.session_id), set(train.session_id))
                        self.assertTrue(np.isfinite(result.score).all())
                    for frame, original in zip((train, valid, sustainable), before):
                        pd.testing.assert_frame_equal(frame, original)

    def test_arrow_string_item_dictionary_uses_training_values(self):
        for dictionary in (False, True):
            def items(values):
                arrow = pa.chunked_array([pa.array(values[:1]), pa.array(values[1:])])
                if dictionary:
                    arrow = arrow.dictionary_encode()
                return pd.Series(arrow, dtype=pd.ArrowDtype(arrow.type))
            train = pd.DataFrame({"session_id": pd.Series([1, 1, 2, 2], dtype="int64[pyarrow]"),
                                  "item_id": items(["x", "y", "y", "x"]), "timestamp": [1, 2, 3, 4]})
            valid = pd.DataFrame({"session_id": [3, 3, 3],
                                  "item_id": items(["unknown", "x", "y"]), "timestamp": [5, 6, 7]})
            sustainable = pd.DataFrame({"item_id": items(["y", "unknown"])})
            result = il.data_loo_values(train, valid, "vmis", "sustainablemrr@1", dict(m=2, k=1), sustainable)
            numeric_train = pd.DataFrame({"session_id": [1, 1, 2, 2], "item_id": [0, 1, 1, 0], "timestamp": [1, 2, 3, 4]})
            numeric_valid = pd.DataFrame({"session_id": [3, 3], "item_id": [0, 1], "timestamp": [6, 7]})
            expected = il.data_loo_values(numeric_train, numeric_valid, "vmis", "sustainablemrr@1",
                                          dict(m=2, k=1), pd.DataFrame({"item_id": [1]}))
            np.testing.assert_array_equal(result.sort_values("session_id").score,
                                          expected.sort_values("session_id").score)

    def test_arrow_csv_and_null_identifier_handling(self):
        from io import BytesIO
        train = pd.read_csv(BytesIO(b"session_id\titem_id\ttimestamp\na\t9223372036854775806\t1\na\t7\t2\nb\t7\t3\nb\t9223372036854775806\t4\n"),
                            sep="\t", engine="pyarrow", dtype_backend="pyarrow")
        valid = train.iloc[:2].copy()
        valid["session_id"] = pd.Series(["v", "v"], dtype="string[pyarrow]").array
        expected = il.data_loo_values(train, valid, "vmis", "mrr@1", dict(m=2, k=1))
        null_rows = pd.DataFrame({"session_id": pd.Series([None, "ignored"], dtype=train.session_id.dtype),
                                  "item_id": pd.Series([7, None], dtype=train.item_id.dtype),
                                  "timestamp": pd.Series([5, 6], dtype=train.timestamp.dtype)})
        actual = il.data_loo_values(pd.concat([train, null_rows], ignore_index=True), valid,
                                    "vmis", "mrr@1", dict(m=2, k=1))
        pd.testing.assert_frame_equal(expected.sort_values("session_id").reset_index(drop=True),
                                      actual.sort_values("session_id").reset_index(drop=True))
        invalid = train.copy()
        invalid.loc[0, "timestamp"] = None
        with self.assertRaisesRegex(ValueError, "timestamp.*null"):
            il.data_loo_values(invalid, valid, "vmis", "mrr@1", dict(m=2, k=1))

    def test_invalid_training_identifiers_are_reported(self):
        valid = pd.DataFrame({"session_id": ["v", "v"], "item_id": ["a", "b"], "timestamp": [1, 2]})
        for ids in [[], [None, None]]:
            train = pd.DataFrame({"session_id": pd.Series(ids, dtype="string"),
                                  "item_id": pd.Series(["a"] * len(ids), dtype="string"),
                                  "timestamp": pd.Series([1] * len(ids), dtype="int64")})
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "valid training session"):
                il.data_loo_values(train, valid, "vmis", "mrr@1", dict(m=2, k=1))

    def test_invalid_timestamp_and_item_types_are_reported(self):
        train = pd.DataFrame({"session_id": [1, 1], "item_id": [10, 11], "timestamp": [1, 2]})
        invalid = train.assign(timestamp=[-1, 2])
        with self.assertRaisesRegex(ValueError, "timestamp"):
            il.data_loo_values(invalid, train, "vmis", "mrr@1", dict(m=2, k=1))
        with self.assertRaisesRegex(ValueError, "Incompatible item identifier types"):
            il.data_loo_values(train, train.assign(item_id=["10", "11"]),
                               "vmis", "mrr@1", dict(m=2, k=1))

    def test_numeric_columns_share_caller_buffers(self):
        frame = pd.DataFrame({"id": np.arange(100, dtype=np.int64),
                              "value": np.arange(100, dtype=np.float64)})
        converted = il._as_polars(frame, ["id", "value"])
        for name in converted.columns:
            self.assertEqual(frame[name].to_numpy().__array_interface__["data"][0],
                             converted[name].to_numpy().__array_interface__["data"][0])
        # Sharing is read-only on the Polars side; transformations leave input intact.
        changed = converted.with_columns(pl.col("id") + 1)
        self.assertEqual(changed["id"][0], 1)
        self.assertEqual(frame["id"][0], 0)


if __name__ == "__main__":
    unittest.main()
