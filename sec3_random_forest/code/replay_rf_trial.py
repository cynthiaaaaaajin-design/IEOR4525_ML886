"""Replay a published tuned RF configuration; no downloads or fitting on import."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

from baseline_models import VALIDATION_SPLITS, load_inputs, score, split_frames
from rf_search_fast import encode_fold, prediction_frame

RESULTS = Path(__file__).resolve().parent / "sections_3_4_results/random_forest_tuning"


def input_fingerprint(frame, columns, target, service):
    """Canonical keyed 2023 selection data, independent of export row order."""
    fields = list(dict.fromkeys(["hour", "zone", "borough", *columns, target,
                                f"{service}_pickups", f"{service}_lag168"]))
    part = frame.loc[(frame.hour >= "2023-01-01") & (frame.hour < "2023-12-01"), fields]
    part = part.sort_values(["hour", "zone"])
    metadata = dict(version="rf_keyed_selection_v1", service=service,
                    fields=fields, predictors=list(columns), rows=len(part))
    h = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for field in fields:
        values = part[field]
        if field == "hour":
            payload = values.to_numpy(dtype="datetime64[ns]").astype("<i8").tobytes()
        elif pd.api.types.is_numeric_dtype(values.dtype):
            array = values.to_numpy(dtype="<f8", copy=True)
            array[array == 0] = 0
            payload = array.tobytes()
        else:
            payload = json.dumps(values.astype(str).tolist(), ensure_ascii=False,
                                 separators=(",", ":")).encode()
        h.update(len(payload).to_bytes(8, "little"))
        h.update(payload)
    return dict(**metadata, sha256=h.hexdigest())


def replay(service, output_dir, feature_dir="features_v2", split_name=None, n_jobs=4):
    config = json.loads((RESULTS / "run_config.json").read_text())
    if service not in config["selected_params"]:
        raise ValueError("Choose yellow or fhvhv.")
    splits = [s for s in VALIDATION_SPLITS if split_name is None or s.name == split_name]
    if not splits:
        raise ValueError("Choose a shared 2023 validation split.")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory; published and old runs are preserved.")
    frame, columns, target, key, _ = load_inputs(feature_dir, service, end_exclusive="2023-12-01")
    fingerprint = input_fingerprint(frame, columns, target, service)
    if fingerprint != config["input_fingerprints"][service]:
        raise ValueError("Selection-period keyed inputs differ from the published snapshot. Check notebook 02 and policy.")
    params = config["selected_params"][service]
    output.mkdir(parents=True, exist_ok=True)
    metrics = []
    for split in splits:
        train, evaluation = split_frames(frame, split)
        x_train, x_eval, encodings = encode_fold(train, evaluation, columns)
        model = RandomForestRegressor(**params, bootstrap=True, n_jobs=n_jobs, random_state=42)
        print(f"START {service} {split.name}: {len(train):,} training rows", flush=True)
        start = time.perf_counter()
        model.fit(x_train, train[target].to_numpy())
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        logs = model.predict(x_eval)
        predict_seconds = time.perf_counter() - start
        pred, threshold = prediction_frame(train, evaluation, service, target, logs)
        folder = output / service / split.name
        folder.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(folder / "random_forest_tuned_predictions.parquet", index=False)
        pd.DataFrame(dict(feature=columns, importance=model.feature_importances_)).to_csv(
            folder / "feature_importance.csv", index=False)
        (folder / "category_encodings.json").write_text(json.dumps(encodings, indent=2))
        row = dict(service=service, feature_set=key, model="random_forest_tuned",
                   split=split.name, train_rows=len(train), busy_threshold=threshold,
                   **params, **score(pred), fit_seconds=fit_seconds, predict_seconds=predict_seconds)
        metrics.append(row)
        pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
        print(f"DONE {service} {split.name}: MAE={row['mae']:.4f}", flush=True)
        del model, x_train, x_eval, train, evaluation, pred
        gc.collect()
    (output / "run_config.json").write_text(json.dumps(dict(
        service=service, params=params, splits=[s.name for s in splits], n_jobs=n_jobs,
        input_fingerprint=fingerprint, python=platform.python_version(),
        sklearn=sklearn.__version__, include_final_test=False), indent=2))
    return pd.DataFrame(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", required=True, choices=["yellow", "fhvhv"])
    parser.add_argument("--split", choices=[s.name for s in VALIDATION_SPLITS])
    parser.add_argument("--feature-dir", default="features_v2")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    replay(args.service, args.output_dir, args.feature_dir, args.split, args.n_jobs)
