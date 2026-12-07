"""Regression checks for input contracts and frozen-selection integrity."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from baseline_models import VALIDATION_SPLITS, load_inputs, run_experiments
from lasso_models import evaluate_lasso_2024, run_lasso, selection_fingerprint
from test_baselines import synthetic_features, write_inputs


class SelectionIntegrityTests(unittest.TestCase):
    def test_legacy_missing_flag_and_raw_month_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_inputs(folder, synthetic_features())
            original = json.loads((folder / "feature_manifest.json").read_text())
            for manifest in ({"synthetic": True}, {**original, "quality_flags": {}}):
                (folder / "feature_manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    load_inputs(folder, "yellow")
            (folder / "feature_manifest.json").write_text(json.dumps(original))
            sets = json.loads((folder / "feature_sets.json").read_text())
            sets["yellow_base"] = [c for c in sets["yellow_base"] if not c.startswith("month_")]+["month"]
            (folder / "feature_sets.json").write_text(json.dumps(sets))
            with self.assertRaisesRegex(ValueError, "cyclic month"):
                load_inputs(folder, "yellow")

    def test_fingerprint_scope_order_types_and_historical_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            full = synthetic_features("2025-01-01")
            write_inputs(folder, full)
            frame, cols, target, *_ = load_inputs(folder, "yellow")
            def fingerprint(data):
                return selection_fingerprint(data, cols, target, "yellow", VALIDATION_SPLITS)
            original = fingerprint(frame)
            self.assertEqual(original, fingerprint(frame.loc[frame.hour < "2023-12-01"]))
            reordered = frame.sample(frac=1, random_state=1).copy()
            reordered["zone"] = reordered.zone.astype(float)
            reordered["borough"] = reordered.borough.astype("category")
            self.assertEqual(original, fingerprint(reordered))
            later = frame.copy()
            later.loc[later.hour >= "2023-12-01", "temp_c"] += 20
            self.assertEqual(original, fingerprint(later))
            for col in ("temp_c", target, "yellow_pickups", "yellow_lag168", "borough"):
                changed = frame.copy()
                changed.loc[0, col] = "different" if col == "borough" else changed.loc[0, col]+1
                self.assertNotEqual(original, fingerprint(changed), col)
            self.assertNotEqual(original, fingerprint(frame.iloc[1:]))

    def test_incomplete_selection_rejected_before_loading_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs"
            inputs.mkdir()
            write_inputs(inputs, synthetic_features())
            run_lasso(inputs, root / "selection", services=["yellow"], alphas=[.001],
                      splits=[VALIDATION_SPLITS[0]])
            with patch("lasso_models.load_inputs") as loader:
                with self.assertRaisesRegex(ValueError, "five canonical"):
                    evaluate_lasso_2024(root / "selection", inputs, root / "out",
                                        services=["yellow"], evaluate_2024=True)
                loader.assert_not_called()
            self.assertFalse((root / "out").exists())

    def test_append_only_export_accepted_and_historical_mutations_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, selection = root / "inputs", root / "selection"
            inputs.mkdir()
            full = synthetic_features("2025-01-01")
            write_inputs(inputs, full.loc[full.hour < "2023-12-01"])
            run_lasso(inputs, selection, services=["yellow"], alphas=[.001])
            write_inputs(inputs, full.sample(frac=1, random_state=2))
            manifest = json.loads((inputs / "feature_manifest.json").read_text())
            manifest["study_end_exclusive"] = "2025-01-01"
            (inputs / "feature_manifest.json").write_text(json.dumps(manifest))
            evaluate_lasso_2024(selection, inputs, root / "extended",
                                services=["yellow"], evaluate_2024=True)
            config_path = selection / "run_config.json"
            original_config = json.loads(config_path.read_text())
            without_fingerprint = {k: v for k, v in original_config.items()
                                   if k != "selection_fingerprints"}
            config_path.write_text(json.dumps(without_fingerprint))
            with patch("lasso_models.load_inputs") as loader:
                with self.assertRaisesRegex(ValueError, "Missing selection fingerprints"):
                    evaluate_lasso_2024(selection, inputs, root / "old_config",
                                        services=["yellow"], evaluate_2024=True)
                loader.assert_not_called()
            config_path.write_text(json.dumps(original_config))
            for change in ("predictor", "target", "missing_row"):
                changed = full.copy()
                if change == "predictor":
                    changed.loc[0, "temp_c"] += 20
                elif change == "target":
                    changed.loc[0, "yellow_pickups"] += 1
                    changed.loc[0, "y_yellow"] = np.log1p(changed.loc[0, "yellow_pickups"])
                else:
                    changed = changed.iloc[1:]
                changed.to_parquet(inputs / "features.parquet", index=False)
                out = root / change
                with self.assertRaisesRegex(ValueError, "Selection-era inputs changed"):
                    evaluate_lasso_2024(selection, inputs, out,
                                        services=["yellow"], evaluate_2024=True)
                self.assertFalse(out.exists())
                self.assertFalse(list(root.glob(f".{change}.*")))

    def test_baseline_comparison_requires_same_actual_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, baseline = root / "inputs", root / "baseline"
            inputs.mkdir()
            frame = synthetic_features()
            write_inputs(inputs, frame)
            splits = [VALIDATION_SPLITS[0]]
            run_experiments(inputs, baseline, services=["yellow"], splits=splits)
            # Descriptive manifest changes and appended future rows do not
            # affect the inputs used for this validation comparison.
            write_inputs(inputs, synthetic_features("2023-09-01"))
            manifest_path = inputs / "feature_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["study_end_exclusive"] = "2023-09-01"
            manifest_path.write_text(json.dumps(manifest))
            run_lasso(inputs, root / "matching", services=["yellow"],
                      alphas=[.001], splits=splits, baseline_dir=baseline)
            # Same keys, feature lists and manifest, different actual targets.
            frame["yellow_pickups"] += 100
            frame["y_yellow"] = np.log1p(frame.yellow_pickups)
            frame.to_parquet(inputs / "features.parquet", index=False)
            with patch("lasso_models.fit_lasso_path") as fit:
                with self.assertRaisesRegex(ValueError, "Baseline and Lasso inputs differ"):
                    run_lasso(inputs, root / "mixed", services=["yellow"],
                              alphas=[.001], splits=splits, baseline_dir=baseline)
                fit.assert_not_called()

    def test_modified_alpha_rejected_before_loading_final_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, selection = root / "inputs", root / "selection"
            inputs.mkdir()
            write_inputs(inputs, synthetic_features("2023-12-01"))
            run_lasso(inputs, selection, services=["yellow"], alphas=[.001, .1])
            path = selection / "selected_alphas.csv"
            choices = pd.read_csv(path)
            choices["selected_alpha"] = .1 if choices.selected_alpha.iloc[0] != .1 else .001
            choices.to_csv(path, index=False)
            with patch("lasso_models.load_inputs") as loader:
                with self.assertRaisesRegex(ValueError, "Frozen alpha differs"):
                    evaluate_lasso_2024(selection, inputs, root / "final",
                                        services=["yellow"], evaluate_2024=True)
                loader.assert_not_called()
            self.assertFalse((root / "final").exists())

    def test_baseline_final_requires_all_training_months(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs"
            inputs.mkdir()
            frame = synthetic_features("2025-01-01")
            frame = frame.loc[~((frame.hour.dt.year == 2023) & (frame.hour.dt.month == 12))]
            write_inputs(inputs, frame)
            with patch("baseline_models.HistoricalMean.fit") as fit:
                with self.assertRaisesRegex(ValueError, "twelve 2023 months"):
                    run_experiments(inputs, root / "final", services=["yellow"],
                                    splits=[], include_final_test=True)
                fit.assert_not_called()
            self.assertFalse(list((root / "final").rglob("*_predictions.parquet")))

    def test_failure_on_second_service_leaves_no_partial_final_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, selection, output = root / "inputs", root / "selection", root / "final"
            inputs.mkdir()
            write_inputs(inputs, synthetic_features("2025-01-01"))
            run_lasso(inputs, selection, services=["yellow"], alphas=[.001])
            config_path = selection / "run_config.json"
            config = json.loads(config_path.read_text())
            config["services"].append("fhvhv")
            config["selected_alphas"]["fhvhv"] = config["selected_alphas"]["yellow"]
            config["selection_fingerprints"]["fhvhv"] = config["selection_fingerprints"]["yellow"]
            config_path.write_text(json.dumps(config))
            choices = pd.read_csv(selection / "selected_alphas.csv")
            extra = choices.assign(service="fhvhv")
            pd.concat([choices, extra]).to_csv(selection / "selected_alphas.csv", index=False)
            def loader(feature_dir, service, **kwargs):
                if service == "fhvhv":
                    # The first service has already written staged predictions.
                    self.assertTrue(list(root.glob(".final.*/yellow/test_2024/lasso_predictions.parquet")))
                    raise RuntimeError("Second service failed")
                return load_inputs(feature_dir, service, **kwargs)
            with patch("lasso_models.load_inputs", side_effect=loader):
                with self.assertRaisesRegex(RuntimeError, "Second service"):
                    evaluate_lasso_2024(selection, inputs, output, evaluate_2024=True)
            self.assertFalse(output.exists())
            self.assertFalse(list(root.glob(".final.*")))


if __name__ == "__main__":
    unittest.main()
