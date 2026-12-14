import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
import pandas as pd

from baseline_models import linear_model, load_inputs
from model_input_policy import (YELLOW_GAP_START, YELLOW_GAP_END,
                                transform_linear_numeric, valid_model_rows, input_policy_metadata,
                                cyclic_month_values)
from test_baselines import synthetic_features, write_inputs


class InputPolicyTests(unittest.TestCase):
    def test_cyclic_month_geometry_and_validation(self):
        values = cyclic_month_values([1, 4, 7, 10, 12])
        np.testing.assert_allclose(values[:4], [[0, 1], [1, 0], [0, -1], [-1, 0]], atol=1e-14)
        np.testing.assert_allclose(np.square(values).sum(axis=1), 1)
        self.assertLess(np.linalg.norm(values[4]-values[0]), np.linalg.norm(values[2]-values[0]))
        for invalid in [[0], [13], [1.5], [np.nan]]:
            with self.assertRaises(ValueError):
                cyclic_month_values(invalid)

    def test_cyclic_month_enters_linear_model_without_log_or_one_hot(self):
        frame = pd.DataFrame({"zone": [1]*12, "month": np.arange(1, 13)})
        frame[["month_sin", "month_cos"]] = cyclic_month_values(frame.month)
        target = 2+0.5*frame.month_sin-0.3*frame.month_cos
        model = linear_model(list(frame)).fit(frame, target)
        names = model.named_steps["preprocess"].get_feature_names_out()
        self.assertIn("numeric__month_sin", names)
        self.assertIn("numeric__month_cos", names)
        self.assertFalse(any(name.startswith("categorical__month") for name in names))
        np.testing.assert_allclose(model.predict(frame), target, atol=1e-8)
        transformed = transform_linear_numeric(frame[["month_sin", "month_cos"]])
        np.testing.assert_allclose(transformed, frame[["month_sin", "month_cos"]])

    def test_saved_quality_flag_is_used_and_stale_flags_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            frame = synthetic_features()
            write_inputs(folder, frame)
            meta = {"model_input_policy": input_policy_metadata(),
                    "quality_flags": {"yellow_base": "valid_yellow_base"}}
            (folder / "feature_manifest.json").write_text(json.dumps(meta))
            frame["valid_yellow_base"] = True
            frame.to_parquet(folder / "features.parquet", index=False)
            loaded, *_ = load_inputs(folder, "yellow")
            self.assertEqual(len(loaded), len(frame))
            frame.loc[0, "valid_yellow_base"] = False
            frame.to_parquet(folder / "features.parquet", index=False)
            with self.assertRaisesRegex(ValueError, "quality flag disagrees"):
                load_inputs(folder, "yellow")
            meta["model_input_policy"]["version"] = "v3_shared_quality_flags_no_month"
            (folder / "feature_manifest.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "policy is stale"):
                load_inputs(folder, "yellow")

    def test_log_counts_signed_trend_and_unchanged_weather_duration(self):
        raw = pd.DataFrame({"yellow_roll3": [3., 1.], "yellow_trend3": [2., -3.],
                            "yellow_lag1": [0., 8.], "temp_c": [-10., 25.],
                            "yellow_dur_lag1": [10., 30.]})
        actual = transform_linear_numeric(raw)
        np.testing.assert_allclose(actual.yellow_trend3, np.log1p([3., 1.])-np.log1p([1., 4.]))
        np.testing.assert_allclose(actual.yellow_lag1, np.log1p([0., 8.]))
        np.testing.assert_array_equal(actual.temp_c, raw.temp_c)
        np.testing.assert_array_equal(actual.yellow_dur_lag1, raw.yellow_dur_lag1)
        self.assertEqual(raw.yellow_roll3.iloc[0], 3.)

    def test_gap_mask_exact_dependencies_and_service_isolation(self):
        hours = pd.date_range('2023-09-01', '2023-11-01', freq='h')
        columns = ['yellow_roll168', 'yellow_samehour_4wk']
        actual = valid_model_rows(hours, 'yellow', columns)
        expected = []
        for hour in hours:
            timestamps = [hour] + [hour-pd.Timedelta(hours=k) for k in [*range(1,169),336,504,672]]
            expected.append(not any(YELLOW_GAP_START <= t < YELLOW_GAP_END for t in timestamps))
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(valid_model_rows(hours, 'fhvhv', ['fhvhv_roll168']).all())
        cross = valid_model_rows(hours, 'fhvhv', columns)
        self.assertTrue(cross[hours.get_loc(YELLOW_GAP_START)])
        self.assertFalse(cross[hours.get_loc(YELLOW_GAP_START+pd.Timedelta(hours=1))])

    def test_raw_month_is_not_encoded_or_passed_as_numeric(self):
        raw = pd.DataFrame({'zone':[1,2,1,2], 'month':[1,1,2,2],
                            'yellow_lag1':[1.,2.,3.,4.]})
        model = linear_model(list(raw)).fit(raw,[1.,2.,3.,4.])
        names = model.named_steps['preprocess'].get_feature_names_out()
        self.assertFalse(any('month' in name for name in names))
        altered = raw.copy();altered['month']=11
        np.testing.assert_allclose(model.predict(raw), model.predict(altered))


if __name__=='__main__':
    unittest.main()
