"""Convergence option contracts; run against the installed wheel."""
import unittest

import numpy as np
import pandas as pd
import polars as pl
import illoominate as il


class ShapleyApiTests(unittest.TestCase):
    def test_methods_preserve_public_schemas_for_both_models(self):
        train = pd.DataFrame({"session_id": [40, 40, 10, 10, 90, 90],
                              "item_id": [1, 2, 1, 3, 2, 3],
                              "timestamp": [1, 2, 1, 2, 1, 2]})
        valid = pd.DataFrame({"session_id": [5, 5], "item_id": [1, 2],
                              "timestamp": [1, 2]})
        params = dict(m=3, k=2)
        for model in ["vmis", "tifu"]:
            if model == "tifu":
                train = train.rename(columns={"session_id": "user_id"})
                valid = valid.rename(columns={"session_id": "user_id"})
                train["basket_id"] = [1, 2, 3, 4, 5, 6]
                valid["basket_id"] = 7
                valid["user_id"] = 40
                params.update(r_b=0.7, r_g=0.8, alpha=0.37)
            id_column = "session_id" if model == "vmis" else "user_id"
            for method in [None, "mcse", "mape"]:
                options = dict(max_iterations=4, min_iterations=4, convergence_check_every=1,
                               convergence_threshold=0, seed=17)
                if method is not None:
                    options["convergence_method"] = method
                with self.subTest(model=model, method=method):
                    result = il.data_shapley_values(train, valid, model, "mrr@21", params,
                                                    mc_convergence_params=options)
                    self.assertEqual(set(result.columns), {id_column, "score"})
                    self.assertEqual(set(result[id_column]), {10, 40, 90})
                    self.assertTrue(np.isfinite(result.score).all())

    def test_polars_boundary_accepts_methods_and_rejects_unknown_method(self):
        train = pl.DataFrame({"session_id": [0, 0], "item_id": [1, 2],
                              "timestamp": [1, 2]})
        valid = pl.DataFrame({"session_id": [0, 0], "item_id": [1, 2],
                              "timestamp": [3, 4]})
        sustainable = pl.DataFrame({"item_id": []}, schema={"item_id": pl.Int64})
        params = dict(m=1, k=1)
        mc = dict(max_iterations=4, convergence_threshold=0)
        results = []
        for method in ["mcse", "mape"]:
            results.append(il.data_shapley_polars(train, valid, "vmis", "mrr@21",
                                                  params, sustainable,
                                                  mc_convergence_params=dict(mc, convergence_method=method)))
        self.assertTrue(results[0].equals(results[1]))
        with self.assertRaisesRegex(ValueError, "convergence_method"):
            il.data_shapley_polars(train, valid, "vmis", "mrr@21",
                                   params, sustainable,
                                   mc_convergence_params=dict(mc, convergence_method="unknown"))
        with self.assertRaisesRegex(ValueError, "convergence_method"):
            il.data_shapley_values(train.to_pandas(), valid.to_pandas(), "vmis", "mrr@21",
                                  params, mc_convergence_params=dict(mc, convergence_method="unknown"))

    def test_controls_must_be_separate_from_model_params(self):
        for key, value in dict(convergence_method="mcse", convergence_threshold=0.1,
                               max_iterations=4, min_iterations=4,
                               convergence_check_every=1, seed=42).items():
            for function in (il.data_shapley_values, il.data_shapley_polars):
                extra = {} if function is il.data_shapley_values else {"sustainable": None}
                with self.subTest(key=key, function=function.__name__):
                    with self.assertRaisesRegex(ValueError, "belong in mc_convergence_params"):
                        function(None, None, "vmis", "mrr@21", dict(m=1, k=1, **{key: value}), **extra)
        for function in (il.data_shapley_values, il.data_shapley_polars):
            extra = {} if function is il.data_shapley_values else {"sustainable": None}
            with self.assertRaisesRegex(ValueError, "Unknown mc_convergence_params keys"):
                function(None, None, "vmis", "mrr@21", dict(m=1, k=1),
                         mc_convergence_params={"k": 2}, **extra)


if __name__ == "__main__":
    unittest.main()
