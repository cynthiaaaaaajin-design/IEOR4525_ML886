"""Historical-mean and ordinary-least-squares experiments for notebook 03.

No downloads or model fitting happen on import. Counts and same-hour targets
are never inferred as predictors: only feature_sets.json selects predictors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from model_input_policy import (input_policy_metadata, transform_linear_numeric,
                                valid_model_rows)


@dataclass(frozen=True)
class TimeSplit:
    name: str
    train_end: str  # exclusive
    eval_start: str
    eval_end: str  # exclusive


VALIDATION_SPLITS = tuple(
    TimeSplit(f"val_2023_{m:02d}", f"2023-{m:02d}-01",
              f"2023-{m:02d}-01", str(pd.Timestamp(2023, m, 1) + pd.offsets.MonthBegin()))
    for m in range(7, 12)
)
FINAL_SPLIT = TimeSplit("test_2024", "2024-01-01", "2024-01-01", "2025-01-01")
CATEGORICAL = {"zone", "borough", "hour_of_day", "day_of_week", "month"}


class HistoricalMean:
    """Mean log1p demand by zone × weekday × hour, estimated on training only.

Fallback for an unseen cell: zone mean, then global mean. This estimates the
same log target as OLS; expm1(mean(log1p(y))) is NOT arithmetic mean count.
"""
    keys = ["zone", "day_of_week", "hour_of_day"]

    def fit(self, frame, target):
        history = frame[self.keys].copy()
        history["target"] = np.asarray(target)
        self.cells_ = history.groupby(self.keys, observed=True)["target"].mean()
        self.zones_ = history.groupby("zone", observed=True)["target"].mean()
        self.global_ = float(history.target.mean())
        return self

    def predict(self, frame):
        keys = pd.MultiIndex.from_frame(frame[self.keys])
        result = self.cells_.reindex(keys).to_numpy()
        zone_fallback = frame.zone.map(self.zones_).to_numpy(dtype=float)
        result = np.where(np.isnan(result), zone_fallback, result)
        return np.where(np.isnan(result), self.global_, result)


def linear_model(columns):
    categorical = [c for c in columns if c in CATEGORICAL and c != "month"]
    numeric = [c for c in columns if c not in CATEGORICAL]
    # Keep sparse output for millions of zone-hour observations. All fitted
    # transformations live inside the fold-specific pipeline.
    encoding = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", drop="first",
                                     sparse_output=True), categorical),
        ("numeric", Pipeline([
            ("functional_form", FunctionTransformer(transform_linear_numeric,
                                                     feature_names_out="one-to-one")),
            ("scale", StandardScaler(with_mean=False)),
        ]), numeric),
    ], sparse_threshold=1.0)
    return Pipeline([("preprocess", encoding), ("regression", LinearRegression())])


def load_inputs(feature_dir, service, feature_key=None, end_exclusive=None):
    feature_dir = Path(feature_dir)
    names = ["features.parquet", "feature_sets.json", "feature_manifest.json"]
    missing = [str(feature_dir / n) for n in names if not (feature_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(
            "Prepared feature files are missing. Ask the data owner to share the "
            "three features_v2 files, or run notebooks 01 and 02. Missing: " + ", ".join(missing))
    sets = json.loads((feature_dir / names[1]).read_text())
    manifest = json.loads((feature_dir / names[2]).read_text())
    key = feature_key or f"{service}_base"
    columns = sets[key]
    target = sets["targets"][service]
    unsafe = set(sets["targets"].values()) | {"hour"}
    unsafe |= {c for c in columns if c.endswith("_pickups")}
    if len(columns) != len(set(columns)) or set(columns) & unsafe:
        raise ValueError("Feature list contains duplicate columns, targets or current-hour counts.")
    needed = list(dict.fromkeys(["zone", "borough", "hour", "hour_of_day", "day_of_week",
                                f"{service}_pickups", f"{service}_lag168", target, *columns]))
    quality_flag = manifest.get("quality_flags", {}).get(key)
    if manifest.get("model_input_policy") != input_policy_metadata():
        raise ValueError("Shared feature policy is stale; rerun notebook 02.")
    if not quality_flag or not {"month_sin", "month_cos"}.issubset(columns) or "month" in columns:
        raise ValueError("Current shared policy requires a quality flag and cyclic month predictors; rerun notebook 02.")
    needed.append(quality_flag)
    filters = [("hour", "<", pd.Timestamp(end_exclusive))] if end_exclusive else None
    frame = pd.read_parquet(feature_dir / names[0], columns=needed, filters=filters)
    frame["hour"] = pd.to_datetime(frame.hour)
    if frame.hour.dt.tz is not None:
        raise ValueError("Expected the feature notebook's naive New York local timestamps.")
    if frame.empty or frame[needed].isna().any().any() or frame.duplicated(["zone", "hour"]).any():
        raise ValueError("Empty features, missing values, or duplicate zone-hour keys.")
    if not np.allclose(frame[target], np.log1p(frame[f"{service}_pickups"]), rtol=1e-5):
        raise ValueError("Target does not equal log1p pickup counts.")
    numeric = frame.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy()).all() or (frame[f"{service}_pickups"] < 0).any():
        raise ValueError("Invalid numeric features or negative counts.")
    before = len(frame)
    valid = valid_model_rows(frame.hour, service, columns)
    stored = frame[quality_flag].to_numpy()
    if stored.dtype != bool or not np.array_equal(stored, valid):
        raise ValueError(f"Saved quality flag disagrees with model policy: {quality_flag}")
    frame = frame.loc[valid]
    frame = frame.sort_values(["hour", "zone"]).reset_index(drop=True)
    frame.attrs["input_policy"] = {**input_policy_metadata(),
                                   "rows_before_policy": before,
                                   "rows_excluded_for_source_anomaly": before - len(frame)}
    return frame, columns, target, key, manifest


def split_frames(frame, split):
    if pd.Timestamp(split.train_end) > pd.Timestamp(split.eval_start):
        raise ValueError("Training and evaluation overlap.")
    train = frame.loc[(frame.hour >= "2023-01-01") & (frame.hour < split.train_end)]
    evaluation = frame.loc[(frame.hour >= split.eval_start) & (frame.hour < split.eval_end)]
    if train.empty or evaluation.empty:
        raise ValueError(f"No training/evaluation data for {split.name}; check dataset coverage.")
    # Check for missing whole months. Missing hours within a month must also be
    # reviewed against the preparation/feature manifests (DST/weather exclusions).
    expected_months = pd.period_range(split.eval_start,
                                     pd.Timestamp(split.eval_end) - pd.Timedelta(hours=1), freq="M")
    if not set(expected_months).issubset(set(evaluation.hour.dt.to_period("M"))):
        raise ValueError(f"Missing evaluation months in {split.name}.")
    if split == FINAL_SPLIT and set(train.hour.dt.month) != set(range(1, 13)):
        raise ValueError("Final refit requires eligible data from all twelve 2023 months.")
    if train.hour.max() >= evaluation.hour.min():
        raise ValueError("Training must strictly precede evaluation.")
    return train, evaluation


def selection_fingerprint(frame, columns, target, service, splits):
    """Hash keyed selection inputs, independent of export length and row order.

    Include exactly the union of training/evaluation windows and metric inputs.
    Numeric fields use float64, timestamps nanoseconds, and text UTF-8 strings.
    Later appended observations cannot change this selection-era identity.
    """
    mask = np.zeros(len(frame), dtype=bool)
    for split in splits:
        mask |= ((frame.hour >= "2023-01-01") & (frame.hour < split.train_end)).to_numpy()
        mask |= ((frame.hour >= split.eval_start) & (frame.hour < split.eval_end)).to_numpy()
    fields = list(dict.fromkeys(["hour", "zone", "borough", "hour_of_day", "day_of_week",
                                *columns, target, f"{service}_pickups", f"{service}_lag168"]))
    part = frame.loc[mask, fields].sort_values(["hour", "zone"])
    metadata = {"version": "selection_xy_v1", "service": service, "predictors": list(columns),
                "target": target, "fields": fields, "rows": len(part),
                "splits": [asdict(split) for split in splits],
                "policy": input_policy_metadata()}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    # Hash one column at a time to limit memory on full zone-hour panels.
    for field in fields:
        values = part[field]
        if field == "hour":
            payload = values.to_numpy(dtype="datetime64[ns]").astype("<i8").tobytes()
        elif pd.api.types.is_numeric_dtype(values.dtype):
            numeric = values.to_numpy(dtype="<f8", copy=True)
            numeric[numeric == 0] = 0  # canonicalize signed zero
            payload = numeric.tobytes()
        else:
            payload = json.dumps(values.astype(str).tolist(), ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8")
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return {**metadata, "sha256": digest.hexdigest()}


def training_statistics(train, service):
    """Per-zone seasonal MASE scale, using training targets only.

    lag168 is already timestamp-aligned by notebook 02 on the complete hourly
    grid. Never use shift(168) on the filtered feature table, which has gaps.
    Warmup observations may supply the historical counterpart of early targets.
    """
    count = f"{service}_pickups"
    errors = (train[count] - train[f"{service}_lag168"]).abs()
    scales = errors.groupby(train.zone, observed=True).mean()
    zone_means = train.groupby("zone", observed=True)[count].mean()
    q1, q2 = zone_means.quantile([1 / 3, 2 / 3])
    levels = pd.Series(np.where(zone_means <= q1, "low",
                               np.where(zone_means <= q2, "medium", "high")), index=zone_means.index)
    return scales, levels, float(train[count].quantile(.95))


def score(predictions):
    error = predictions.pred_count - predictions.actual_count
    scale = predictions.mase_scale.to_numpy(dtype=float)
    valid = np.isfinite(scale) & (scale > 0)
    scaled = np.abs(error.to_numpy()[valid]) / scale[valid]
    return {
        "n": len(predictions), "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mase": float(scaled.mean()) if valid.any() else np.nan,
        "mase_n": int(valid.sum()), "mase_coverage": float(valid.mean()),
        "log_rmse": float(np.sqrt(np.mean(np.square(predictions.pred_log - predictions.actual_log)))),
    }


@contextmanager
def atomic_output_directory(destination):
    """Publish a complete run, removing staged artifacts if any step fails."""
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        yield staging
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def run_experiments(feature_dir="features_v2", output_dir="results/baselines",
                    services=("yellow", "fhvhv"), include_final_test=False,
                    feature_keys=None, splits=None):
    """Run fixed models on expanding folds; final test requires explicit opt-in.

    Custom splits/output_dir support small integration tests; production defaults
    are the assignment's five validation folds. No validation model is reused.
    """
    chosen_splits = list(VALIDATION_SPLITS if splits is None else splits)
    if include_final_test:
        chosen_splits.append(FINAL_SPLIT)
    if not chosen_splits or not services:
        raise ValueError("At least one service and split are required.")
    # Even a custom split must opt in to touching held-out target outcomes.
    if not include_final_test and any(pd.Timestamp(s.eval_end) > pd.Timestamp("2024-01-01")
                                      or pd.Timestamp(s.train_end) > pd.Timestamp("2024-01-01")
                                      for s in chosen_splits):
        raise ValueError("2024 evaluation requires include_final_test=True.")
    with atomic_output_directory(output_dir) as out:
        summary, breakdowns, source_manifests, input_policies = [], [], {}, {}
        fingerprints = {}
        for service in services:
            frame, columns, target, key, manifest = load_inputs(
                feature_dir, service, (feature_keys or {}).get(service),
                max(max(s.train_end, s.eval_end) for s in chosen_splits))
            fingerprints[service] = selection_fingerprint(frame, columns, target, service, chosen_splits)
            source_manifests[service] = manifest
            input_policies[service] = frame.attrs["input_policy"]
            # Default validation does not inspect 2024 target outcomes in summaries.
            for split in chosen_splits:
                train, evaluation = split_frames(frame, split)
                scales, levels, busy_threshold = training_statistics(train, service)
                run_meta = {"service": service, "feature_set": key, "split": split.name,
                            "train_rows": len(train), "train_first_hour": str(train.hour.min()),
                            "train_last_hour": str(train.hour.max()),
                            "eval_first_hour": str(evaluation.hour.min()),
                            "eval_last_hour": str(evaluation.hour.max()),
                            "busy_threshold": busy_threshold,
                            "input_frame_mb": float(train.memory_usage(deep=True).sum() / 1e6)}
                # The weekly-naive comparator is not fitted; observed last-week
                # demand is available in rolling one-hour-ahead evaluation.
                models = {"historical_mean": HistoricalMean(),
                          "linear_regression": linear_model(columns), "seasonal_naive": None}
                for name, model in models.items():
                    start = time.perf_counter()
                    if model is not None:
                        model.fit(train[columns], train[target])
                    fit_seconds = time.perf_counter() - start
                    start = time.perf_counter()
                    if model is None:
                        counts = evaluation[f"{service}_lag168"].to_numpy(dtype=float)
                        logs = np.log1p(counts)
                    else:
                        logs = np.maximum(model.predict(evaluation[columns]), 0)
                        with np.errstate(over="raise", invalid="raise"):
                            counts = np.expm1(logs)
                    if not np.isfinite(counts).all():
                        raise ValueError(f"Nonfinite predictions from {name} in {split.name}.")
                    predict_seconds = time.perf_counter() - start
                    pred = evaluation[["zone", "borough", "hour", "hour_of_day"]].copy()
                    pred["actual_count"] = evaluation[f"{service}_pickups"].to_numpy()
                    pred["actual_log"] = evaluation[target].to_numpy()
                    pred["pred_count"], pred["pred_log"] = counts, logs
                    pred["mase_scale"] = pred.zone.map(scales)
                    pred["demand_level"] = pred.zone.map(levels).fillna("unseen_zone")
                    pred["busy"] = pred.actual_count > busy_threshold
                    meta = {**run_meta, "model": name}
                    summary.append({**meta, **score(pred), "fit_seconds": fit_seconds,
                                    "predict_seconds": predict_seconds,
                                    "predict_us_per_row": 1e6 * predict_seconds / len(pred)})
                    for dimension in ("borough", "hour_of_day", "demand_level", "busy"):
                        for group, part in pred.groupby(dimension, observed=True, sort=False):
                            breakdowns.append({**meta, "dimension": dimension,
                                               "group": str(group), **score(part)})
                    folder = out / service / split.name
                    folder.mkdir(parents=True, exist_ok=True)
                    pred.to_parquet(folder / f"{name}_predictions.parquet", index=False)
                    if name == "linear_regression":
                        names = model.named_steps["preprocess"].get_feature_names_out()
                        pd.DataFrame({"feature": names, "coefficient": model.named_steps["regression"].coef_}).to_csv(
                            folder / "linear_coefficients.csv", index=False)
                        (folder / "linear_intercept.json").write_text(json.dumps(
                            {"intercept": float(model.named_steps["regression"].intercept_),
                             "note": "Coefficients apply to encoded/scaled features and the log target."}, indent=2))
                    print(f"{service} | {split.name} | {name}: MAE={summary[-1]['mae']:.3f}", flush=True)
                    del pred
            del frame
        summary = pd.DataFrame(summary)
        breakdowns = pd.DataFrame(breakdowns)
        summary.to_csv(out / "metrics.csv", index=False)
        breakdowns.to_csv(out / "error_breakdowns.csv", index=False)
        config = {
            "services": list(services), "splits": [asdict(s) for s in chosen_splits],
            "include_final_test": include_final_test,
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "source_manifests": source_manifests, "input_fingerprints": fingerprints,
            "model_input_policy": input_policy_metadata(), "service_input_policies": input_policies,
            "source_feature_sets_sha256": hashlib.sha256((Path(feature_dir) / "feature_sets.json").read_bytes()).hexdigest(),
            "model_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "target": "log1p pickups; historical mean averages this log target",
            "prediction": "clip log predictions at zero, then expm1; no smearing correction",
            "mase": "mean per-row absolute error / per-zone training mean abs(count-lag168); zero/missing scales excluded with coverage reported",
            "busy": "actual demand > training global 95th percentile; descriptive evaluation slice only",
            "demand_level": "zone training mean demand tertiles; ties may leave empty groups",
            "memory": "input_frame_mb is deep training-frame memory, NOT peak process memory",
            "forecast_protocol": "rolling one-hour-ahead with earlier observed demand, not a year-ahead forecast",
        }
        (out / "run_config.json").write_text(json.dumps(config, indent=2))
    return summary, breakdowns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", default="features_v2")
    parser.add_argument("--output-dir", default="results/baselines")
    parser.add_argument("--services", nargs="+", default=["yellow", "fhvhv"])
    parser.add_argument("--include-final-test", action="store_true")
    args = parser.parse_args()
    run_experiments(args.feature_dir, args.output_dir, args.services, args.include_final_test)
