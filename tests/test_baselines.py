"""Small synthetic checks; no NYC downloads or final-test outcomes required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from model_input_policy import cyclic_month_values, input_policy_metadata, valid_model_rows

from baseline_models import (HistoricalMean, TimeSplit, VALIDATION_SPLITS,
                             linear_model, load_inputs, run_experiments,
                             score, split_frames, training_statistics)


def synthetic_features(end="2023-08-01"):
    # Calendar-complete toy panel spanning a warmup, training and validation.
    hours = pd.date_range("2022-12-01", end, freq="h", inclusive="left")
    rows = []
    for zone in (1, 2, 3):
        t = np.arange(len(hours))
        counts = (zone * 4 + hours.hour.to_numpy() // 4 + (t // 168) % 5).astype(float)
        lag = np.r_[np.full(168, np.nan), counts[:-168]]
        rows.append(pd.DataFrame({
            "zone": zone, "borough": f"borough_{zone}", "hour": hours,
            "hour_of_day": hours.hour, "day_of_week": hours.dayofweek,
            "month": hours.month, "temp_c": 10 + np.sin(t / 24),
            "yellow_lag168": lag, "yellow_pickups": counts, "y_yellow": np.log1p(counts),
        }))
    frame = pd.concat(rows, ignore_index=True).dropna()
    frame = frame.loc[frame.hour >= "2023-01-01"].reset_index(drop=True)
    frame[["month_sin", "month_cos"]] = cyclic_month_values(frame.month)
    frame["valid_yellow_base"] = valid_model_rows(frame.hour, "yellow", ["yellow_lag168"])
    return frame


def write_inputs(folder, frame):
    frame.to_parquet(folder / "features.parquet", index=False)
    columns = ["zone", "borough", "hour_of_day", "day_of_week", "month_sin", "month_cos", "temp_c", "yellow_lag168"]
    (folder / "feature_sets.json").write_text(json.dumps({
        "yellow_base": columns, "targets": {"yellow": "y_yellow"}}))
    (folder / "feature_manifest.json").write_text(json.dumps({"synthetic": True, "model_input_policy": input_policy_metadata(),
        "quality_flags": {"yellow_base": "valid_yellow_base"}}))
    return columns


class BaselineTests(unittest.TestCase):
    def test_historical_mean_and_fallbacks(self):
        x = pd.DataFrame({"zone": [1, 1, 2], "day_of_week": [0, 0, 0], "hour_of_day": [8, 8, 8]})
        model = HistoricalMean().fit(x, [1., 3., 8.])
        query = pd.DataFrame({"zone": [1, 1, 99], "day_of_week": [0, 1, 0], "hour_of_day": [8, 9, 8]})
        np.testing.assert_allclose(model.predict(query), [2., 2., 4.])

    def test_time_splits_hold_out_future(self):
        frame = synthetic_features()
        train, val = split_frames(frame, VALIDATION_SPLITS[0])
        self.assertLess(train.hour.max(), val.hour.min())
        self.assertTrue((val.hour.dt.month == 7).all())
        altered = frame.copy()
        altered.loc[altered.hour >= "2023-07-01", "y_yellow"] += 1000
        train2, _ = split_frames(altered, VALIDATION_SPLITS[0])
        pd.testing.assert_frame_equal(train, train2)

    def test_mase_zero_scale_and_timestamp_lag(self):
        # Missing rows make positional shift invalid; use the supplied actual
        # seven-day history rather than row distance.
        train = pd.DataFrame({"zone": [1, 1, 2], "yellow_pickups": [8., 10., 0.],
                              "yellow_lag168": [4., 4., 0.]})
        scales, _, _ = training_statistics(train, "yellow")
        self.assertEqual(scales.loc[1], 5.)
        pred = pd.DataFrame({"actual_count": [10., 0.], "pred_count": [5., 2.],
                             "actual_log": np.log1p([10., 0.]), "pred_log": np.log1p([5., 2.]),
                             "mase_scale": [5., 0.]})
        metrics = score(pred)
        self.assertEqual(metrics["mae"], 3.5)
        self.assertEqual(metrics["mase"], 1.)
        self.assertEqual(metrics["mase_coverage"], .5)

    def test_preprocessing_is_training_only(self):
        frame = synthetic_features()
        train, val = split_frames(frame, VALIDATION_SPLITS[0])
        cols = ["zone", "hour_of_day", "temp_c", "yellow_lag168"]
        model = linear_model(cols).fit(train[cols], train.y_yellow)
        scaler = model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
        expected = train[["temp_c", "yellow_lag168"]].copy()
        expected["yellow_lag168"] = np.log1p(expected.yellow_lag168)
        np.testing.assert_allclose(scaler.mean_, expected.mean())
        means = scaler.mean_.copy()
        query = val[cols].copy()
        query["temp_c"] = 1e6
        self.assertTrue(np.isfinite(model.predict(query)).all())
        np.testing.assert_array_equal(scaler.mean_, means)

    def test_end_to_end_and_no_overwrite(self):
        frame = synthetic_features()
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "features"
            folder.mkdir()
            write_inputs(folder, frame)
            output = Path(root) / "results"
            summary, breakdowns = run_experiments(folder, output, services=["yellow"],
                                                   splits=[VALIDATION_SPLITS[0]])
            self.assertEqual(set(summary.model), {"historical_mean", "linear_regression", "seasonal_naive"})
            self.assertEqual(len(summary), 3)
            self.assertTrue(np.isfinite(summary[["mae", "rmse", "mase"]]).all().all())
            self.assertEqual(set(breakdowns.dimension), {"borough", "hour_of_day", "demand_level", "busy"})
            self.assertTrue((output / "run_config.json").is_file())
            pred = pd.read_parquet(output / "yellow/val_2023_07/linear_regression_predictions.parquet")
            self.assertTrue((pred.pred_count >= 0).all())
            self.assertEqual(len(pred), len(frame.loc[frame.hour.dt.month == 7]))
            with self.assertRaises(FileExistsError):
                run_experiments(folder, output, services=["yellow"], splits=[VALIDATION_SPLITS[0]])

    def test_final_failure_on_second_service_cleans_partial_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder, output = root / "features", root / "final"
            folder.mkdir()
            write_inputs(folder, synthetic_features("2025-01-01"))

            def load_service(feature_dir, service, *args):
                if service == "fhvhv":
                    self.assertTrue(list(root.glob(".final.*/yellow/test_2024/*_predictions.parquet")))
                    raise RuntimeError("Second service failed")
                return load_inputs(feature_dir, service, *args)

            with patch("baseline_models.load_inputs", side_effect=load_service):
                with self.assertRaisesRegex(RuntimeError, "Second service failed"):
                    run_experiments(folder, output, splits=[], include_final_test=True)
            self.assertFalse(output.exists())
            self.assertFalse(list(root.glob(".final.*")))
            # A failed run does not block a successful retry at the same path.
            run_experiments(folder, output, services=["yellow"], splits=[], include_final_test=True)
            self.assertTrue((output / "metrics.csv").is_file())
            self.assertTrue((output / "run_config.json").is_file())

    def test_unsafe_feature_list_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            write_inputs(folder, synthetic_features())
            config = json.loads((folder / "feature_sets.json").read_text())
            config["yellow_base"].append("yellow_pickups")
            (folder / "feature_sets.json").write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                load_inputs(folder, "yellow")

    def test_parquet_filter_does_not_read_future_targets(self):
        with tempfile.TemporaryDirectory() as root:
            frame = synthetic_features()
            future = frame.iloc[:1].copy()
            future["hour"] = pd.Timestamp("2024-02-01")
            future["y_yellow"] = np.nan
            folder = Path(root)
            write_inputs(folder, pd.concat([frame, future], ignore_index=True))
            loaded, *_ = load_inputs(folder, "yellow", end_exclusive="2024-01-01")
            self.assertLess(loaded.hour.max(), pd.Timestamp("2024-01-01"))
            with self.assertRaises(ValueError):
                run_experiments(folder, folder / "out", services=["yellow"], splits=[
                    TimeSplit("invalid", "2024-01-01", "2024-01-01", "2025-01-01")])


if __name__ == "__main__":
    unittest.main()
