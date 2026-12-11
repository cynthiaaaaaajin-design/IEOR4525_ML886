"""Evaluation integrity and aggregation tests; no real trips or 2024 outcomes."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from section5_evaluation import (MODELS, SPLITS, XGB, align_predictions,
                                 analyze_predictions, equal_fold_summary,
                                 load_published, pool_metrics, score_rows,
                                 validate_predictions, zone_busy_thresholds, run)


def predictions(month=7):
    return pd.DataFrame({
        "zone": [161, 161, 2], "hour": [f"2023-{month:02d}-10 16:00", f"2023-{month:02d}-10 17:00", f"2023-{month:02d}-10 18:00"],
        "borough": ["Manhattan", "Manhattan", "Queens"],
        "actual_count": [10., 0., 4.], "pred_count": [8., 3., 5.],
        "mase_scale": [2., 0., np.nan], "demand_level": ["high", "high", "low"],
        "busy": [True, False, False],
    })


class Section5Tests(unittest.TestCase):
    def aligned(self):
        return {m: validate_predictions(predictions().sample(frac=1, random_state=i), SPLITS[0])
                for i, m in enumerate(MODELS)}

    def test_alignment_is_keyed_not_positional(self):
        aligned, coverage = align_predictions(self.aligned())
        self.assertTrue(all(r["dropped_n"] == 0 for r in coverage))
        pd.testing.assert_frame_equal(aligned[MODELS[0]], aligned[MODELS[-1]])

    def test_missing_keys_require_explicit_intersection(self):
        frames = self.aligned()
        frames[MODELS[-1]] = frames[MODELS[-1]].iloc[1:]
        with self.assertRaisesRegex(ValueError, "key sets differ"):
            align_predictions(frames)
        aligned, coverage = align_predictions(frames, True)
        self.assertEqual(len(aligned[MODELS[0]]), 2)
        self.assertEqual(coverage[0]["dropped_n"], 1)

    def test_conflicting_truth_scales_and_labels_rejected(self):
        for column, value in [("actual_count", 99), ("mase_scale", 99),
                              ("borough", "Bronx"), ("demand_level", "medium"), ("busy", True)]:
            with self.subTest(column=column):
                frames = self.aligned()
                frames[MODELS[-1]].iloc[0, frames[MODELS[-1]].columns.get_loc(column)] = value
                with self.assertRaisesRegex(ValueError, "Conflicting"):
                    align_predictions(frames)

    def test_conflicts_outside_common_intersection_are_not_hidden(self):
        frames = self.aligned()
        frames[MODELS[-1]] = frames[MODELS[-1]].iloc[1:]
        frames[MODELS[1]].iloc[0, frames[MODELS[1]].columns.get_loc("actual_count")] = 100
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            align_predictions(frames, True)

    def test_duplicate_future_invalid_and_wrong_fold_inputs(self):
        bad_frames = [pd.concat([predictions(), predictions().iloc[:1]]),
                      predictions().assign(hour="2024-07-10 16:00"),
                      predictions().assign(hour="2023-08-10 16:00"),
                      predictions().assign(pred_count=np.inf),
                      predictions().assign(actual_count=-1),
                      predictions().assign(busy="unknown")]
        for frame in bad_frames:
            with self.subTest(frame=str(frame.iloc[0].to_dict())):
                with self.assertRaises(ValueError):
                    validate_predictions(frame, SPLITS[0])

    def test_bias_and_mase_coverage(self):
        result = score_rows(predictions())
        self.assertEqual(result["mae"], 2.)
        self.assertAlmostEqual(result["rmse"], np.sqrt(14 / 3))
        self.assertAlmostEqual(result["bias"], 2 / 3)
        self.assertAlmostEqual(result["underprediction_rate"], 1 / 3)
        self.assertEqual(result["mase"], 1.)
        self.assertEqual(result["mase_n"], 1)

    def test_pooled_rmse_and_mase_use_correct_weights(self):
        frame = predictions()
        parts = [frame.iloc[:1], frame.iloc[1:]]
        folds = pd.DataFrame([{"service": "yellow", "model": "lasso", "split": str(i), **score_rows(p)}
                              for i, p in enumerate(parts)])
        result = pool_metrics(folds, ["service", "model"]).iloc[0]
        expected = score_rows(frame)
        for col in ("mae", "rmse", "mase", "bias", "mean_actual", "mase_coverage"):
            self.assertAlmostEqual(result[col], expected[col])
        self.assertNotAlmostEqual(equal_fold_summary(folds).iloc[0].rmse, result.rmse)

    def test_published_sources_and_known_scores(self):
        primary, variants, audit, groups = load_published()
        self.assertEqual(len(primary), 50)
        self.assertFalse(audit.all_five_key_identity_verified.any())
        self.assertEqual(set(groups.model), set(MODELS[:3]))
        summary = equal_fold_summary(primary).set_index(["service", "model"])
        self.assertAlmostEqual(summary.loc[("yellow", "xgboost"), "mae"], 2.3819079181)
        self.assertAlmostEqual(summary.loc[("fhvhv", "xgboost"), "mae"], 10.6100489911)
        self.assertIn("xgboost_tuned_trial_002", set(variants.model))

    def test_thresholds_never_use_validation_or_future_demand(self):
        features = pd.DataFrame({"zone": [1, 1, 1, 2, 2],
                                 "hour": pd.to_datetime(["2023-01-01", "2023-06-30", "2023-07-01", "2023-01-01", "2023-07-01"]),
                                 "yellow_pickups": [10., 20., 100000., 0., 100000.]})
        first = zone_busy_thresholds(features, "yellow", SPLITS[0])
        features.loc[features.hour >= "2023-07-01", "yellow_pickups"] = 9999999.
        second = zone_busy_thresholds(features, "yellow", SPLITS[0])
        pd.testing.assert_series_equal(first, second)
        self.assertAlmostEqual(first.loc[1], 19.5)
        self.assertEqual(first.loc[2], 0)

    def test_all_zero_mase_scales_preserve_missing_metric(self):
        result = score_rows(predictions().assign(mase_scale=0.))
        self.assertTrue(np.isnan(result["mase"]))
        self.assertEqual(result["mase_coverage"], 0.)

    def test_failed_run_does_not_publish_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "bad.json"
            manifest.write_text(json.dumps({"services": ["yellow"], "predictions": []}))
            with self.assertRaisesRegex(ValueError, "exactly five"):
                run(root / "report", predictions=manifest)
            self.assertFalse((root / "report").exists())
            self.assertFalse(list(root.glob(".section5-*")))

    def test_manifest_end_to_end_csv_and_parquet(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            entries = []
            for month, split in enumerate(SPLITS, 7):
                for i, model in enumerate(MODELS):
                    suffix = ".parquet" if i % 2 else ".csv"
                    file = root / f"{split}_{model}{suffix}"
                    frame = predictions(month)
                    if suffix == ".parquet":
                        frame.to_parquet(file, index=False)
                    else:
                        frame.to_csv(file, index=False)
                    entries.append({"service": "yellow", "split": split, "model": model,
                                    "source_model": XGB["yellow"] if model == "xgboost" else model,
                                    "path": file.name})
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"services": ["yellow"], "predictions": entries}))
            out = root / "out"
            run(out, predictions=manifest)
            folds = pd.read_csv(out / "aligned_fold_metrics.csv")
            pooled = pd.read_csv(out / "aligned_group_pooled.csv")
            self.assertEqual(len(folds), 25)
            self.assertEqual(len(pd.read_csv(out / "alignment_coverage.csv")), 25)
            self.assertTrue((out / "fixed_forecast_example.csv").exists())
            rush = pooled.loc[pooled.dimension.eq("case")]
            self.assertEqual(len(rush), 5)
            self.assertTrue((rush.bias == .5).all())
            self.assertFalse((out / "zone_busy_thresholds.csv").exists())
            self.assertTrue((out / "manhattan_evening.png").exists())
            with self.assertRaises(FileExistsError):
                run(out)


if __name__ == "__main__":
    unittest.main()
