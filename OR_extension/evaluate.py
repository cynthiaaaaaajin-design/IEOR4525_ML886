"""Fit frozen Yellow XGBoost models, score the 2024 holdout, and export OR inputs."""

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost as xgb

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baseline_models import (FINAL_SPLIT, VALIDATION_SPLITS, atomic_output_directory,
                             load_inputs, score, selection_fingerprint, split_frames,
                             training_statistics)
from tree_models import encode
from prepare import sha256


def verify_selection_inputs(original, expanded, predictors, target, service):
    prior, prior_predictors, prior_target, _, _ = load_inputs(original, service)
    if prior_predictors != predictors or prior_target != target:
        raise ValueError("Expanded export changed the published predictors or target.")
    original_fingerprint = selection_fingerprint(
        prior, predictors, target, service, VALIDATION_SPLITS
    )
    del prior
    expanded_fingerprint = selection_fingerprint(
        expanded, predictors, target, service, VALIDATION_SPLITS
    )
    if original_fingerprint != expanded_fingerprint:
        raise ValueError("Expanded export changed the 2023 validation selection inputs.")
    return original_fingerprint


def save_or_inputs(train, evaluation, predictions, zone_file, config, output):
    zones = pd.read_csv(zone_file).rename(columns={"LocationID": "zone", "Zone": "zone_name"})
    zones = zones.loc[zones.Borough.eq(config["borough"]), [
        "zone", "zone_name", "centroid_lat", "centroid_lon"
    ]].sort_values("zone")
    if zones.empty or zones.zone.duplicated().any() or zones.isna().any().any():
        raise ValueError("OR requires a nonempty, unique set of zones with coordinates.")

    in_scope = lambda frame: (
        frame.zone.isin(zones.zone)
        & frame.day_of_week.isin(config["weekdays"])
        & frame.hour_of_day.ge(config["first_hour"])
        & frame.hour_of_day.lt(config["end_hour_exclusive"])
    )
    history = train.loc[in_scope(train), ["zone", "hour", "day_of_week", "hour_of_day", "yellow_pickups"]]
    history = history.loc[history.groupby("hour").zone.transform("size").eq(len(zones))]
    mean_by_zone = history.groupby(["day_of_week", "hour_of_day", "zone"], observed=True).yellow_pickups.mean()
    mean_by_zone = mean_by_zone.rename("training_mean_zone_pickups").reset_index()

    rows = evaluation.loc[in_scope(evaluation), [
        "zone", "hour", "day_of_week", "hour_of_day", "yellow_drop_lag1"
    ]].rename(columns={"yellow_drop_lag1": "prior_hour_dropoffs"})
    rows = rows.loc[rows.groupby("hour").zone.transform("size").eq(len(zones))]
    if rows.empty:
        raise ValueError("No 2024 hours cover every Manhattan zone.")
    rows = rows.merge(mean_by_zone, on=["day_of_week", "hour_of_day", "zone"], validate="many_to_one")
    expected_size = len(rows)
    rows = rows.merge(predictions, on=["zone", "hour"], validate="one_to_one")
    if len(rows) != expected_size or rows.groupby("hour").zone.size().ne(len(zones)).any():
        raise ValueError("OR input joins lost a zone-hour.")

    by_hour = rows.groupby("hour")
    fleet_size = by_hour.training_mean_zone_pickups.transform("sum")
    total_dropoffs = by_hour.prior_hour_dropoffs.transform("sum")
    rows["assumed_fleet_size"] = fleet_size
    rows["starting_supply"] = rows.training_mean_zone_pickups
    nonzero = total_dropoffs.gt(0)
    rows.loc[nonzero, "starting_supply"] = (
        fleet_size[nonzero] * rows.loc[nonzero, "prior_hour_dropoffs"] / total_dropoffs[nonzero]
    )
    if not np.allclose(by_hour.starting_supply.sum(), by_hour.assumed_fleet_size.first()):
        raise ValueError("Starting supply does not account for the full assumed fleet.")
    rows.sort_values(["hour", "zone"]).to_parquet(
        output / "or_inputs.parquet", index=False, compression="zstd"
    )
    zones.to_csv(output / "or_zones.csv", index=False)

    latitudes = np.radians(zones.centroid_lat.to_numpy())
    longitudes = np.radians(zones.centroid_lon.to_numpy())
    dlat = latitudes[:, None] - latitudes
    dlon = longitudes[:, None] - longitudes
    haversine = np.sin(dlat / 2) ** 2 + (
        np.cos(latitudes[:, None]) * np.cos(latitudes) * np.sin(dlon / 2) ** 2
    )
    distances = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    pd.DataFrame({
        "origin_zone": np.repeat(zones.zone.to_numpy(), len(zones)),
        "destination_zone": np.tile(zones.zone.to_numpy(), len(zones)),
        "movement_cost_km": distances.ravel(),
    }).to_csv(output / "or_movement_costs.csv", index=False)

    calendar = pd.date_range("2024-01-01", "2025-01-01", freq="h", inclusive="left")
    candidates = calendar[
        calendar.dayofweek.isin(config["weekdays"])
        & (calendar.hour >= config["first_hour"])
        & (calendar.hour < config["end_hour_exclusive"])
    ]
    excluded = candidates.difference(pd.DatetimeIndex(rows.hour.unique()))
    pd.DataFrame({"hour": excluded}).to_csv(output / "or_excluded_hours.csv", index=False)
    return {"zones": len(zones), "candidate_hours": len(candidates),
            "retained_hours": rows.hour.nunique(), "zone_hour_rows": len(rows),
            "zero_prior_dropoff_hours": rows.loc[~nonzero, "hour"].nunique()}


def evaluate(prepared, previous_features, destination):
    start = perf_counter()
    protocol_path = Path(__file__).with_name("protocol.json")
    config = json.loads(protocol_path.read_text())
    service = config["service"]
    features = prepared / "features_v2"
    frame, predictors, target, key, _ = load_inputs(
        features, service, config["feature_set"], end_exclusive=FINAL_SPLIT.eval_end
    )
    fingerprint = verify_selection_inputs(previous_features, frame, predictors, target, service)
    print(f"Verified identical selection inputs: {fingerprint['rows']:,} eligible 2023 rows.", flush=True)
    train, test = split_frames(frame, FINAL_SPLIT)
    del frame
    print(f"Training rows: {len(train):,} · 2024 test rows: {len(test):,}", flush=True)
    predictors_train, predictors_test = encode(train, test, predictors, "xgboost")
    scales, _, _ = training_statistics(train, service)
    output_rows = test[["zone", "hour", "borough", "yellow_pickups"]].rename(
        columns={"yellow_pickups": "actual_count"}
    ).copy()
    output_rows["mase_scale"] = output_rows.zone.map(scales)
    model_scores, monthly_scores, settings = [], [], {}

    with atomic_output_directory(destination) as output:
        for variant, params in config["variants"].items():
            settings[variant] = {**config["booster"], **params}
            estimator = xgb.XGBRegressor(**settings[variant])
            t = perf_counter()
            print(f"Fitting {variant} with {params['n_estimators']} rounds.", flush=True)
            estimator.fit(predictors_train, train[target])
            fit_seconds = perf_counter() - t
            estimator.save_model(output / f"{variant}.ubj")
            t = perf_counter()
            pred_log = np.maximum(estimator.predict(predictors_test).astype(np.float64), 0)
            predict_seconds = perf_counter() - t
            counts = np.expm1(pred_log)
            if not np.isfinite(counts).all():
                raise ValueError(f"Nonfinite predictions for {variant}.")
            output_rows[f"pred_count_{variant}"] = counts
            scoring = output_rows[["hour", "actual_count", "mase_scale"]].assign(
                actual_log=test[target], pred_log=pred_log, pred_count=counts
            )
            metrics = {"model": variant, **score(scoring), "fit_seconds": fit_seconds,
                       "predict_seconds": predict_seconds}
            model_scores.append(metrics)
            for month, part in scoring.groupby(scoring.hour.dt.to_period("M"), sort=True):
                monthly_scores.append({"model": variant, "month": str(month), **score(part)})
            print(json.dumps(metrics), flush=True)
            del estimator, scoring
        del predictors_train, predictors_test
        output_rows.to_parquet(output / "predictions_2024.parquet", index=False, compression="zstd")
        pd.DataFrame(model_scores).to_csv(output / "metrics_2024.csv", index=False)
        pd.DataFrame(monthly_scores).to_csv(output / "metrics_2024_monthly.csv", index=False)
        or_summary = save_or_inputs(
            train, test, output_rows, prepared / "nyc_taxi_data_v2" / "zones.csv", config["or"], output
        )
        provenance = {
            "service": service, "feature_set": key, "selection_fingerprint": fingerprint,
            "protocol_sha256": sha256(protocol_path), "actual_parameters": settings,
            "test_metrics_aggregation": "Pooled retained 2024 rows; MASE excludes zero or missing training scales.",
            "train_rows": len(train), "test_rows": len(test),
            "train_first_hour": str(train.hour.min()), "train_last_hour": str(train.hour.max()),
            "test_first_hour": str(test.hour.min()), "test_last_hour": str(test.hour.max()),
            "feature_hashes": {file.name: sha256(file) for file in sorted(features.iterdir()) if file.is_file()},
            "python": platform.python_version(), "xgboost": xgb.__version__,
            "pandas": pd.__version__, "numpy": np.__version__,
            "or_input_summary": or_summary, "wall_seconds": perf_counter() - start,
        }
        (output / "run_config.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print(f"OR input coverage: {or_summary}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--previous-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.prepared.resolve(), args.previous_features.resolve(), args.output.resolve())
