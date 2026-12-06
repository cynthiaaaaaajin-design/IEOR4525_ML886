"""Final-test API checks use synthetic data only; never access NYC 2024 data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from baseline_models import VALIDATION_SPLITS
from lasso_models import evaluate_lasso_2024, fit_lasso_path, run_lasso
from test_baselines import synthetic_features, write_inputs


class FinalLassoTests(unittest.TestCase):
    def test_default_does_not_read_held_out_data(self):
        with patch("lasso_models.load_inputs") as loader:
            with self.assertRaisesRegex(ValueError, "evaluate_2024=True"):
                evaluate_lasso_2024("nonexistent-selection")
            loader.assert_not_called()

    def test_fixed_alpha_full_year_refit_and_test_target_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, selection = root / "features", root / "selection"
            inputs.mkdir()
            frame = synthetic_features(end="2025-01-01")
            write_inputs(inputs, frame)
            run_lasso(inputs, selection, services=["yellow"], alphas=[.001, .01],
                      splits=[VALIDATION_SPLITS[0]])
            alpha = float(pd.read_csv(selection / "selected_alphas.csv").selected_alpha.iloc[0])
            first_out = root / "first_final"
            with patch("lasso_models.fit_lasso_path", wraps=fit_lasso_path) as fit:
                metrics, groups = evaluate_lasso_2024(
                    selection, inputs, first_out, services=["yellow"], evaluate_2024=True)
                self.assertEqual(fit.call_count, 1)
                training, _, _, alphas = fit.call_args.args
                self.assertEqual(alphas, [alpha])
                self.assertEqual(set(training.hour.dt.year), {2023})
                self.assertEqual(set(training.hour.dt.month), set(range(1, 13)))
            first = joblib.load(first_out / "yellow/test_2024/lasso_model.joblib")
            predictions = pd.read_parquet(first_out / "yellow/test_2024/lasso_predictions.parquet")
            self.assertEqual(set(predictions.hour.dt.year), {2024})
            self.assertEqual(set(predictions.hour.dt.month), set(range(1, 13)))
            self.assertEqual(metrics.alpha.iloc[0], alpha)
            config = json.loads((first_out / "run_config.json").read_text())
            self.assertFalse(config["alpha_search_performed"])
            self.assertTrue(config["test_2024_evaluated"])
            self.assertEqual(len(groups.loc[groups.dimension == "month"]), 12)
            # Change only held-out targets; fitted coefficients and forecasts
            # must remain identical even though evaluation errors change.
            future = frame.hour >= "2024-01-01"
            frame.loc[future, "yellow_pickups"] += 1000
            frame.loc[future, "y_yellow"] = np.log1p(frame.loc[future, "yellow_pickups"])
            frame.to_parquet(inputs / "features.parquet", index=False)
            second_out = root / "second_final"
            second_metrics, _ = evaluate_lasso_2024(
                selection, inputs, second_out, services=["yellow"], evaluate_2024=True)
            second = joblib.load(second_out / "yellow/test_2024/lasso_model.joblib")
            np.testing.assert_array_equal(first["coefficient"], second["coefficient"])
            self.assertEqual(first["intercept"], second["intercept"])
            self.assertEqual(first["alpha"], second["alpha"])
            self.assertGreater(second_metrics.mae.iloc[0], metrics.mae.iloc[0])
            second_predictions = pd.read_parquet(second_out / "yellow/test_2024/lasso_predictions.parquet")
            np.testing.assert_array_equal(predictions.pred_count, second_predictions.pred_count)
            with self.assertRaises(FileExistsError):
                evaluate_lasso_2024(selection, inputs, first_out,
                                    services=["yellow"], evaluate_2024=True)
            # Reject an incomplete refit year even if the full test year exists.
            partial = frame.loc[~((frame.hour.dt.year == 2023) & (frame.hour.dt.month == 12))]
            partial.to_parquet(inputs / "features.parquet", index=False)
            with self.assertRaisesRegex(ValueError, "twelve 2023 months"):
                evaluate_lasso_2024(selection, inputs, root / "partial",
                                    services=["yellow"], evaluate_2024=True)


if __name__ == "__main__":
    unittest.main()
