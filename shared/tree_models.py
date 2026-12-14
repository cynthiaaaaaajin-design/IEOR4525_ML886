"""Reproduce the untuned Random Forest and XGBoost validation runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

from baseline_models import (CATEGORICAL, VALIDATION_SPLITS, load_inputs, score,
                             split_frames, training_statistics)

SERVICES = ("yellow", "fhvhv")
SPLITS = {split.name: split for split in VALIDATION_SPLITS}
COMMON = {"n_estimators": 100, "n_jobs": 4, "random_state": 42}
BASELINE_PARAMS = {
    "random_forest": {**COMMON, "max_depth": 16},
    "xgboost": {**COMMON, "tree_method": "hist", "enable_categorical": True,
                "objective": "reg:squarederror"},
}


def encode(train, evaluation, columns, model):
    """Use the fold's training data to fit all category encodings."""
    categorical = [column for column in columns if column in CATEGORICAL]
    numeric = [column for column in columns if column not in CATEGORICAL]
    if model == "random_forest":
        encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(train[categorical])

        def transform(frame):
            return hstack([encoder.transform(frame[categorical]),
                           frame[numeric].to_numpy(dtype=np.float32)],
                          format="csr", dtype=np.float32)
    else:
        domains = {column: pd.Index(train[column].unique()) for column in categorical}

        def transform(frame):
            encoded = frame[columns].copy()
            for column, domain in domains.items():
                encoded[column] = pd.Categorical(frame[column], categories=domain)
            return encoded

    return transform(train), transform(evaluation)


def run_fold(feature_dir, service, model, split_id):
    """Return the Section 2-compatible fold metrics and keyed predictions."""
    split = SPLITS[split_id]
    frame, columns, target, key, manifest = load_inputs(
        feature_dir, service, end_exclusive=VALIDATION_SPLITS[-1].eval_end)
    if (not manifest.get("quality_flags", {}).get(key)
            or len(columns) != 29 or not {"month_sin", "month_cos"}.issubset(columns)
            or "month" in columns):
        raise ValueError("The current shared v4 feature lists and validity flags are required.")
    train, evaluation = split_frames(frame, split)
    del frame
    train_x, eval_x = encode(train, evaluation, columns, model)
    params = BASELINE_PARAMS[model]
    if model == "random_forest":
        estimator = RandomForestRegressor(**params)
    else:
        from xgboost import XGBRegressor

        estimator = XGBRegressor(**params)
    start = time.perf_counter()
    estimator.fit(train_x, train[target])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    pred_log = np.maximum(estimator.predict(eval_x).astype(np.float64), 0)
    predict_seconds = time.perf_counter() - start

    if not np.isfinite(pred_log).all():
        raise ValueError("Nonfinite log predictions.")
    with np.errstate(over="raise", invalid="raise"):
        pred_count = np.expm1(pred_log)
    scales, levels, busy_threshold = training_statistics(train, service)
    predictions = evaluation[["zone", "borough", "hour", "hour_of_day"]].copy()
    predictions["actual_count"] = evaluation[f"{service}_pickups"].to_numpy()
    predictions["actual_log"] = evaluation[target].to_numpy()
    predictions["pred_count"] = pred_count
    predictions["pred_log"] = pred_log
    predictions["mase_scale"] = predictions.zone.map(scales)
    predictions["demand_level"] = predictions.zone.map(levels).fillna("unseen_zone")
    predictions["busy"] = predictions.actual_count > busy_threshold
    metrics = {
        "service": service, "feature_set": key, "split": split.name, "train_rows": len(train),
        "train_first_hour": str(train.hour.min()), "train_last_hour": str(train.hour.max()),
        "eval_first_hour": str(evaluation.hour.min()), "eval_last_hour": str(evaluation.hour.max()),
        "busy_threshold": busy_threshold, "input_frame_mb": train.memory_usage(deep=True).sum() / 1e6,
        "model": model, **score(predictions), "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds, "predict_us_per_row": 1e6 * predict_seconds / len(predictions),
    }
    return metrics, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=Path("features_v2"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--service", choices=SERVICES, required=True)
    parser.add_argument("--model", choices=BASELINE_PARAMS, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    args = parser.parse_args()
    fold_dir = args.output_dir / args.service / args.split
    fold_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = fold_dir / f"{args.model}_metrics.csv"
    predictions_path = fold_dir / f"{args.model}_predictions.parquet"
    if metrics_path.exists() or predictions_path.exists():
        parser.error("Use a new output directory to preserve this fold's existing results.")
    metrics, predictions = run_fold(args.feature_dir, args.service, args.model, args.split)
    temporary = predictions_path.with_suffix(".tmp.parquet")
    predictions.to_parquet(temporary, index=False)
    temporary.replace(predictions_path)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"{args.service} {args.split} {args.model}: MAE={metrics['mae']:.4f}")


if __name__ == "__main__":
    main()
