"""Verify sufficient-statistic Lasso against sklearn coordinate descent."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso

from baseline_models import TimeSplit, VALIDATION_SPLITS, split_frames
from lasso_models import fit_lasso_path, predict_at, run_lasso, transformed
from test_baselines import synthetic_features, write_inputs


class LassoTests(unittest.TestCase):
    def test_matches_coordinate_descent_on_same_design(self):
        frame = synthetic_features()
        train, validation = split_frames(frame, VALIDATION_SPLITS[0])
        cols = ["zone", "hour_of_day", "day_of_week", "temp_c", "yellow_lag168"]
        alphas = [0.001, 0.01, 0.1, 1.0]
        model = fit_lasso_path(train, cols, "y_yellow", alphas)
        x = transformed(model, train, cols)
        xv = transformed(model, validation, cols)
        for i, alpha in enumerate(alphas):
            reference = Lasso(alpha=alpha, tol=1e-9, max_iter=20000).fit(x, train.y_yellow)
            ours = np.asarray(xv @ model["coefficients"][i]).ravel() + model["intercepts"][i]
            np.testing.assert_allclose(ours, reference.predict(xv), atol=2e-5, rtol=2e-5)
            self.assertLess(model["kkt_residuals"][i], 1e-5)
        self.assertEqual(np.count_nonzero(model["coefficients"][-1]), 0)

    def test_end_to_end_selection_and_future_guard(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            inputs = root / "features"
            inputs.mkdir()
            write_inputs(inputs, synthetic_features())
            candidates, selected, summary = run_lasso(
                inputs, root / "out", services=["yellow"], alphas=[0.001, 0.01, 0.1],
                splits=[VALIDATION_SPLITS[0]])
            self.assertEqual(len(candidates), 3)
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected.alpha.iloc[0], candidates.loc[candidates.mae.idxmin(), "alpha"])
            self.assertTrue((root / "out/yellow/val_2023_07/lasso_model.joblib").is_file())
            self.assertEqual(summary.model.iloc[0], "lasso")
            with self.assertRaises(ValueError):
                run_lasso(inputs, root / "future", services=["yellow"],
                          splits=[TimeSplit("future", "2024-01-01", "2024-01-01", "2025-01-01")])


if __name__ == "__main__":
    unittest.main()
