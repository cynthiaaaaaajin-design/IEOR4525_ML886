"""Refit five frozen models on 2023 data and compare them on the 2024 holdout."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow
import sklearn
import xgboost
from sklearn.ensemble import RandomForestRegressor

from baseline_models import (
    FINAL_SPLIT, VALIDATION_SPLITS, HistoricalMean, atomic_output_directory,
    linear_model, load_inputs, score, selection_fingerprint, split_frames,
    training_statistics,
)
from lasso_models import fit_lasso_path, predict_at, prediction_frame, transformed
from replay_rf_trial import input_fingerprint as rf_fingerprint
from rf_search_fast import encode_fold
from tree_models import BASELINE_PARAMS, encode


REPO = Path(__file__).resolve().parent
SERVICES = ("yellow", "fhvhv")
MODELS = ("historical_mean", "linear_regression", "lasso", "random_forest", "xgboost")
LASSO_DIR = REPO / "section2_results/validation/lasso"
RF_DIR = REPO / "sections_3_4_results/random_forest_tuning"
XGB_DIR = REPO / "sections_3_4_results/xgboost_tuning"
XGB_FEATURES = REPO / "section5_validation_handoff/features_v2.zip"


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_selections(n_jobs):
    lasso, rf, xgb = [
        json.loads((directory / "run_config.json").read_text())
        for directory in (LASSO_DIR, RF_DIR, XGB_DIR)
    ]
    xgb_folds = pd.read_csv(XGB_DIR / "all_candidate_fold_metrics.csv")
    lasso_choices = pd.read_csv(LASSO_DIR / "selected_alphas.csv").set_index("service")
    if lasso["test_2024_evaluated"] or xgb["include_final_test"]:
        raise ValueError("The selection sources must be validation-only.")
    if lasso["splits"] != [asdict(split) for split in VALIDATION_SPLITS]:
        raise ValueError("Lasso selection must cover the five canonical validation folds.")
    settings = {}
    for service in SERVICES:
        alpha = float(lasso_choices.loc[service, "selected_alpha"])
        if alpha != lasso["selected_alphas"][service] or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"Invalid frozen Lasso alpha for {service}.")
        choices = [choice for choice in xgb["shortlist"]
                   if choice["service"] == service and "mae" in choice["best_for"]]
        if len(choices) != 1:
            raise ValueError(f"Expected one XGBoost candidate selected by MAE for {service}.")
        choice = choices[0]
        rows = xgb_folds.loc[(xgb_folds.service == service)
                             & (xgb_folds.trial == choice["trial"])]
        expected_splits = sorted(split.name for split in VALIDATION_SPLITS)
        if sorted(rows.split) != expected_splits or not rows.best_rounds.gt(0).all():
            raise ValueError(f"Invalid XGBoost round history for {service}.")
        rounds = rows.sort_values("split").best_rounds.astype(int).tolist()
        settings[service] = {
            "lasso_alpha": alpha,
            "random_forest": {**rf["selected_params"][service], "bootstrap": True,
                              "random_state": 42, "n_jobs": n_jobs},
            "xgboost_trial": choice["trial"],
            "xgboost_rounds_by_fold": rounds,
            "xgboost": {**BASELINE_PARAMS["xgboost"], **choice["params"],
                        "n_estimators": int(np.median(rounds)), "n_jobs": n_jobs},
        }
    return settings, lasso, rf, xgb


def check_selection_data(frame, predictors, target, service, selection_features, lasso, rf):
    fingerprint = selection_fingerprint(frame, predictors, target, service, VALIDATION_SPLITS)
    if fingerprint != lasso["selection_fingerprints"][service]:
        raise ValueError(f"2023 inputs differ from Lasso selection for {service}.")
    if rf_fingerprint(frame, predictors, target, service) != rf["input_fingerprints"][service]:
        raise ValueError(f"2023 inputs differ from Random Forest selection for {service}.")
    prior, prior_predictors, prior_target, _, _ = load_inputs(
        selection_features, service, end_exclusive=VALIDATION_SPLITS[-1].eval_end
    )
    if (prior_predictors != predictors or prior_target != target
        or selection_fingerprint(prior, predictors, target, service, VALIDATION_SPLITS) != fingerprint):
        raise ValueError(f"2023 inputs differ from XGBoost selection for {service}.")
    return fingerprint


def predict_model(name, train, test, predictors, target, settings):
    if name == "lasso":
        estimator = fit_lasso_path(train, predictors, target, [settings["lasso_alpha"]])
        start = perf_counter()
        logs, counts = predict_at(estimator, transformed(estimator, test, predictors), 0)
        return logs, counts, estimator["fit_seconds"], perf_counter() - start

    if name == "random_forest":
        train_x, test_x, _ = encode_fold(train, test, predictors)
        estimator = RandomForestRegressor(**settings[name])
    elif name == "xgboost":
        train_x, test_x = encode(train, test, predictors, name)
        estimator = xgboost.XGBRegressor(**settings[name])
    else:
        train_x, test_x = train[predictors], test[predictors]
        estimator = HistoricalMean() if name == "historical_mean" else linear_model(predictors)

    start = perf_counter()
    estimator.fit(train_x, train[target])
    fit_seconds = perf_counter() - start
    start = perf_counter()
    logs = np.maximum(estimator.predict(test_x).astype(np.float64), 0)
    with np.errstate(over="raise", invalid="raise"):
        counts = np.expm1(logs)
    if not np.isfinite(counts).all():
        raise ValueError(f"Nonfinite predictions for {name}.")
    return logs, counts, fit_seconds, perf_counter() - start


def run(feature_dir, destination, n_jobs):
    settings, lasso, rf, xgb = read_selections(n_jobs)
    if file_hash(feature_dir / "feature_sets.json") != lasso["source_feature_sets_sha256"]:
        raise ValueError("Final feature lists differ from Lasso selection.")

    metrics, breakdowns, coverage, inputs = [], [], [], {}
    with atomic_output_directory(destination) as output, TemporaryDirectory() as temp:
        selection_features = Path(temp) / "features_v2"
        selection_features.mkdir()
        with ZipFile(XGB_FEATURES) as archive:
            for name, digest in xgb["feature_hashes"].items():
                path = selection_features / name
                with archive.open(f"features_v2/{name}") as source, path.open("wb") as target_file:
                    while chunk := source.read(2**20):
                        target_file.write(chunk)
                if file_hash(path) != digest:
                    raise ValueError(f"XGBoost selection export hash mismatch for {name}.")

        for service in SERVICES:
            print(f"Checking {service} 2023 selection inputs for all tuned models", flush=True)
            frame, predictors, target, feature_set, manifest = load_inputs(
                feature_dir, service, end_exclusive=FINAL_SPLIT.eval_end
            )
            fingerprint = check_selection_data(
                frame, predictors, target, service, selection_features, lasso, rf
            )
            train, test = split_frames(frame, FINAL_SPLIT)
            del frame
            inputs[service] = {
                "feature_set": feature_set, "predictors": predictors,
                "selection_fingerprint": fingerprint, "feature_manifest": manifest,
            }
            coverage.append({
                "service": service, "train_rows": len(train), "test_rows": len(test),
                "train_first_hour": str(train.hour.min()), "train_last_hour": str(train.hour.max()),
                "test_first_hour": str(test.hour.min()), "test_last_hour": str(test.hour.max()),
                "test_hours": test.hour.nunique(), "test_zones": test.zone.nunique(),
            })
            print(f"{service}: {len(train):,} training rows, {len(test):,} common test rows", flush=True)
            statistics = training_statistics(train, service)
            predictions = None
            months = test.hour.dt.to_period("M")
            for name in MODELS:
                print(f"Fitting {service} {name}", flush=True)
                logs, counts, fit_time, predict_time = predict_model(
                    name, train, test, predictors, target, settings[service]
                )
                pred = prediction_frame(test, service, target, logs, counts, statistics)
                result = {"service": service, "model": name, "train_rows": len(train), **score(pred),
                          "fit_seconds": fit_time, "predict_seconds": predict_time}
                metrics.append(result)
                print(f"{service} {name}: MAE={result['mae']:.4f}, RMSE={result['rmse']:.4f}, "
                      f"MASE={result['mase']:.4f} ({fit_time:.1f}s fit)", flush=True)
                if predictions is None:
                    predictions = pred.drop(columns=["pred_count", "pred_log"])
                predictions[f"{name}_pred_count"] = counts
                dimensions = {name: pred[name] for name in ("borough", "hour_of_day",
                                                            "demand_level", "busy")}
                dimensions["month"] = months
                for dimension, values in dimensions.items():
                    for group, part in pred.groupby(values, observed=True, sort=True):
                        breakdowns.append({"service": service, "model": name, "dimension": dimension,
                                           "group": str(group), **score(part)})
                del pred, counts, logs, dimensions, values, part
            predictions.to_parquet(output / f"{service}_predictions_2024.parquet",
                                   index=False, compression="zstd")
            del train, test, predictions

        pd.DataFrame(metrics).to_csv(output / "metrics_2024.csv", index=False)
        pd.DataFrame(breakdowns).to_csv(output / "error_breakdowns_2024.csv", index=False)
        pd.DataFrame(coverage).to_csv(output / "coverage_2024.csv", index=False)
        selection_files = [LASSO_DIR / "run_config.json", LASSO_DIR / "selected_alphas.csv",
                           RF_DIR / "run_config.json", XGB_DIR / "run_config.json",
                           XGB_DIR / "all_candidate_fold_metrics.csv", XGB_FEATURES]
        config = {
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            "runner_sha256": file_hash(Path(__file__)),
            "split": asdict(FINAL_SPLIT), "settings": settings, "inputs": inputs,
            "selection_file_hashes": {str(path.relative_to(REPO)): file_hash(path)
                                      for path in selection_files},
            "feature_hashes": {name: file_hash(feature_dir / name) for name in
                               ("features.parquet", "feature_sets.json", "feature_manifest.json")},
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                         "xgboost": xgboost.__version__, "pyarrow": pyarrow.__version__},
            "forecast_protocol": "One-hour-ahead with observed prior hours and no 2024 refitting.",
            "scoring": "Pooled shared eligible rows per service. Training-only zone MASE scales.",
            "xgboost_selection": "Lowest mean 2023 validation MAE, with median of five best rounds.",
        }
        (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved all 10 model-service evaluations to {destination.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=REPO / "features_v2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--evaluate-2024", action="store_true")
    args = parser.parse_args()
    if not args.evaluate_2024:
        parser.error("Pass --evaluate-2024 after freezing all model specifications.")
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    run(args.feature_dir, args.output, args.jobs)
