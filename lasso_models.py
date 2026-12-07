"""Section 2: training-only Lasso paths and expanding-window alpha selection.

Use public sklearn lasso_path on centered sufficient statistics to avoid
repeatedly scanning millions of rows for every alpha. The objective is exactly
||y-Xb-intercept||²/(2*n) + alpha*||b||_1. No observations are subsampled.
"""
from __future__ import annotations

import hashlib
import json
import platform
import os
import shutil
import tempfile
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import lasso_path
from sklearn.preprocessing import StandardScaler

from baseline_models import (FINAL_SPLIT, VALIDATION_SPLITS, linear_model, load_inputs, score,
                             split_frames, training_statistics)
from model_input_policy import input_policy_metadata

DEFAULT_ALPHAS = np.logspace(-6, 0, 13)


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


def fit_lasso_path(train, columns, target, alphas):
    """Fit preprocessing and an entire Lasso path using only this training fold.

    All encoded columns, including dummies, are scaled to unit training SD so
    L1 penalties are comparable. Centering is done algebraically, keeping the
    large design sparse. The intercept is unpenalized.
    """
    alphas = np.asarray(alphas, dtype=float)
    if alphas.ndim != 1 or not len(alphas) or not np.isfinite(alphas).all() or (alphas <= 0).any():
        raise ValueError("Supply a finite positive alpha grid.")
    start = time.perf_counter()
    encoder = linear_model(columns).named_steps["preprocess"]
    design = encoder.fit_transform(train[columns]).astype(np.float64).tocsc()
    scaler = StandardScaler(with_mean=False)
    design = scaler.fit_transform(design).tocsc()
    y = train[target].to_numpy(dtype=np.float64)
    n = len(y)
    mean_x = np.asarray(design.mean(axis=0)).ravel()
    mean_y = float(y.mean())
    gram = (design.T @ design).toarray() - n * np.outer(mean_x, mean_x)
    gram = (gram + gram.T) / 2
    xy = np.asarray(design.T @ (y - mean_y)).ravel()
    gram_mb = gram.nbytes / 1e6
    del design
    # Factor the centered covariance into a small, equivalent least-squares
    # problem. Its quadratic/linear objective terms exactly match ALL training
    # rows (up to floating-point rank tolerance); only an irrelevant constant
    # changes. This also avoids LARS instability with collinear zone/borough
    # indicators. Coordinate descent still solves the usual Lasso objective.
    eigenvalues, vectors = np.linalg.eigh(gram / n)
    tolerance = max(float(eigenvalues.max()), 1.0) * 1e-12
    if eigenvalues.min() < -100 * tolerance:
        raise RuntimeError("Training covariance is not positive semidefinite.")
    retained = eigenvalues > tolerance
    root = np.sqrt(eigenvalues[retained])
    basis = vectors[:, retained]
    size = max(int(retained.sum()), 1)
    small_x = np.asfortranarray(np.sqrt(size) * root[:, None] * basis.T)
    small_y = np.sqrt(size) * (basis.T @ (xy / n)) / root
    if not retained.any():
        small_x = np.zeros((1, gram.shape[0]), order="F")
        small_y = np.zeros(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        path_alphas, path, dual_gaps, iterations = lasso_path(
            small_x, small_y, alphas=np.sort(alphas)[::-1], precompute=True,
            tol=1e-12, max_iter=500000, return_n_iter=True)
    order = [int(np.argmin(np.abs(path_alphas - a))) for a in alphas]
    coefficients = path[:, order].T
    intercepts = mean_y - coefficients @ mean_x
    kkt = []
    for alpha, coef in zip(alphas, coefficients):
        correlation = (xy - gram @ coef) / n
        active = np.abs(coef) > 1e-9
        violations = np.maximum(np.abs(correlation) - alpha, 0)
        violations[active] = np.abs(correlation[active] - alpha * np.sign(coef[active]))
        kkt.append(float(violations.max(initial=0)))
    tolerances = 1e-3 * alphas + 1e-8
    if np.any(np.asarray(kkt) > tolerances):
        raise RuntimeError(f"Lasso optimality check failed: max KKT residual {max(kkt):.3g}")
    return {
        "encoder": encoder, "scaler": scaler, "alphas": alphas,
        "coefficients": coefficients, "intercepts": intercepts,
        "feature_names": encoder.get_feature_names_out(), "kkt_residuals": kkt,
        "fit_seconds": time.perf_counter() - start, "gram_mb": gram_mb,
        "path_alpha_count": len(path_alphas), "effective_rank": int(retained.sum()),
        "dual_gaps": np.asarray(dual_gaps)[order].tolist(),
        "iterations": np.asarray(iterations)[order].tolist(),
        "solver_warnings": [str(w.message) for w in caught],
    }


def transformed(model, frame, columns):
    return model["scaler"].transform(model["encoder"].transform(frame[columns]))


def predict_at(model, design, index):
    raw = np.asarray(design @ model["coefficients"][index]).ravel() + model["intercepts"][index]
    logs = np.maximum(raw, 0)
    with np.errstate(over="raise", invalid="raise"):
        counts = np.expm1(logs)
    if not np.isfinite(counts).all():
        raise ValueError("Nonfinite Lasso predictions.")
    return logs, counts


def prediction_frame(evaluation, service, target, logs, counts, statistics):
    scales, levels, busy_threshold = statistics
    pred = evaluation[["zone", "borough", "hour", "hour_of_day"]].copy()
    pred["actual_count"] = evaluation[f"{service}_pickups"].to_numpy()
    pred["actual_log"] = evaluation[target].to_numpy()
    pred["pred_count"], pred["pred_log"] = counts, logs
    pred["mase_scale"] = pred.zone.map(scales)
    pred["demand_level"] = pred.zone.map(levels).fillna("unseen_zone")
    pred["busy"] = pred.actual_count > busy_threshold
    return pred


def run_lasso(feature_dir="features_v2", output_dir="results/lasso",
              services=("yellow", "fhvhv"), alphas=DEFAULT_ALPHAS,
              splits=VALIDATION_SPLITS, baseline_dir=None):
    """Tune per-service alpha on five validation folds; never read 2024 targets.

    Selected-alpha validation scores are tuning scores, not independent test
    scores. No final test is exposed by this function.
    """
    splits = list(splits)
    if not splits or any(pd.Timestamp(s.eval_end) > pd.Timestamp("2024-01-01")
                         or pd.Timestamp(s.train_end) > pd.Timestamp("2024-01-01") for s in splits):
        raise ValueError("Lasso selection requires nonempty pre-2024 validation splits.")
    alphas = np.unique(np.asarray(alphas, dtype=float))
    if not len(alphas) or not np.isfinite(alphas).all() or (alphas <= 0).any():
        raise ValueError("Alpha grid must be finite and positive.")
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    candidates, selected_metrics, breakdowns, selections, sources, diagnostics = [], [], [], [], {}, []
    input_policies, fingerprints = {}, {}
    baseline_config = None
    if baseline_dir is not None:
        baseline_dir = Path(baseline_dir)
        baseline_config = json.loads((baseline_dir / "run_config.json").read_text())
        if baseline_config["splits"] != [asdict(s) for s in splits]:
            raise ValueError("Baseline and Lasso must use identical time splits.")
        expected_hash = hashlib.sha256((Path(feature_dir) / "feature_sets.json").read_bytes()).hexdigest()
        if baseline_config["source_feature_sets_sha256"] != expected_hash:
            raise ValueError("Baseline feature lists do not match current input.")
        if baseline_config.get("model_input_policy") != input_policy_metadata():
            raise ValueError("Baseline has a different model-input policy; rerun it first.")
    for service in services:
        frame, columns, target, key, manifest = load_inputs(
            feature_dir, service, end_exclusive=max(s.eval_end for s in splits))
        fingerprints[service] = selection_fingerprint(frame, columns, target, service, splits)
        sources[service] = manifest
        input_policies[service] = frame.attrs["input_policy"]
        if baseline_config is not None and baseline_config["source_manifests"][service] != manifest:
            raise ValueError("Baseline and Lasso data manifests differ.")
        fitted = []
        for split in splits:
            train, evaluation = split_frames(frame, split)
            statistics = training_statistics(train, service)
            model = fit_lasso_path(train, columns, target, alphas)
            start = time.perf_counter()
            design = transformed(model, evaluation, columns)
            transform_seconds = time.perf_counter() - start
            meta = {"service": service, "feature_set": key, "split": split.name,
                    "train_rows": len(train), "train_last_hour": str(train.hour.max()),
                    "eval_first_hour": str(evaluation.hour.min()),
                    "eval_last_hour": str(evaluation.hour.max()),
                    "shared_path_fit_seconds": model["fit_seconds"],
                    "shared_eval_transform_seconds": transform_seconds}
            for i, alpha in enumerate(alphas):
                logs, counts = predict_at(model, design, i)
                pred = prediction_frame(evaluation, service, target, logs, counts, statistics)
                candidates.append({**meta, "alpha": float(alpha), **score(pred),
                                   "nonzero_coefficients": int((np.abs(model["coefficients"][i]) > 1e-9).sum()),
                                   "total_coefficients": len(model["feature_names"]),
                                   "kkt_residual": model["kkt_residuals"][i]})
            folder = out / service / split.name
            folder.mkdir(parents=True, exist_ok=True)
            coef_table = pd.DataFrame(model["coefficients"].T, index=model["feature_names"], columns=alphas)
            coef_table.rename_axis("feature").to_csv(folder / "coefficient_path.csv")
            diagnostics.append({**meta, "path_alpha_count": model["path_alpha_count"],
                                "effective_rank": model["effective_rank"],
                                "max_iterations": max(model["iterations"]),
                                "max_dual_gap": max(model["dual_gaps"]),
                                "gram_mb": model["gram_mb"], "solver_warnings": model["solver_warnings"]})
            fitted.append((split, model, meta, statistics))
            print(f"{service} | {split.name}: fitted {len(alphas)} alphas on full {len(train):,}-row training fold; "
                  f"KKT max={max(model['kkt_residuals']):.2g}", flush=True)
            del design, pred, train, evaluation
        # Choose one alpha per service, NOT a different best alpha for each fold.
        service_candidates = pd.DataFrame([r for r in candidates if r["service"] == service])
        curve = service_candidates.groupby("alpha", as_index=False).agg(
            mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"), mean_mase=("mase", "mean"),
            mean_log_rmse=("log_rmse", "mean"), mean_nonzero=("nonzero_coefficients", "mean"))
        # Prefer stronger regularization for an exact MAE tie.
        best = curve.sort_values(["mean_mae", "alpha"], ascending=[True, False]).iloc[0]
        chosen = float(best.alpha)
        index = int(np.flatnonzero(alphas == chosen)[0])
        selections.append({"service": service, "selected_alpha": chosen,
                           "selection_metric": "equal-fold mean count-scale MAE",
                           "at_grid_boundary": bool(chosen in (alphas.min(), alphas.max())),
                           "validation_mae": float(best.mean_mae)})
        curve.to_csv(out / service / "regularization_curve.csv", index=False)
        for split, model, meta, statistics in fitted:
            _, evaluation = split_frames(frame, split)
            start = time.perf_counter()
            design = transformed(model, evaluation, columns)
            logs, counts = predict_at(model, design, index)
            predict_seconds = time.perf_counter() - start
            pred = prediction_frame(evaluation, service, target, logs, counts, statistics)
            selected_metrics.append({**meta, "model": "lasso", "alpha": chosen,
                                     **score(pred), "predict_seconds": predict_seconds,
                                     "nonzero_coefficients": int((np.abs(model["coefficients"][index]) > 1e-9).sum())})
            folder = out / service / split.name
            pred.to_parquet(folder / "lasso_predictions.parquet", index=False)
            coef = pd.DataFrame({"feature": model["feature_names"], "coefficient": model["coefficients"][index]})
            coef["retained"] = coef.coefficient.abs() > 1e-9
            coef.to_csv(folder / "selected_coefficients.csv", index=False)
            joblib.dump({"encoder": model["encoder"], "scaler": model["scaler"], "columns": columns,
                         "alpha": chosen, "coefficient": model["coefficients"][index],
                         "intercept": float(model["intercepts"][index]), "target": target}, folder / "lasso_model.joblib")
            for dimension in ("borough", "hour_of_day", "demand_level", "busy"):
                for group, part in pred.groupby(dimension, observed=True, sort=False):
                    breakdowns.append({"service": service, "split": split.name, "model": "lasso",
                                       "dimension": dimension, "group": str(group), **score(part)})
        print(f"SELECTED {service}: alpha={chosen:.6g}, mean validation MAE={best.mean_mae:.3f}", flush=True)
        del frame, fitted
    candidate_table = pd.DataFrame(candidates)
    selected_table = pd.DataFrame(selected_metrics)
    candidate_table.to_csv(out / "alpha_validation_metrics.csv", index=False)
    selected_table.to_csv(out / "selected_lasso_metrics.csv", index=False)
    pd.DataFrame(breakdowns).to_csv(out / "error_breakdowns.csv", index=False)
    pd.DataFrame(selections).to_csv(out / "selected_alphas.csv", index=False)
    comparison = selected_table.copy()
    if baseline_dir is not None:
        base = pd.read_csv(baseline_dir / "metrics.csv")
        base = base[base.service.isin(services)]
        if set(base.feature_set) != {f"{s}_base" for s in services}:
            raise ValueError("Baseline comparison must use the same base feature sets.")
        comparison = pd.concat([base, comparison], ignore_index=True)
    comparison.to_csv(out / "section2_fold_metrics.csv", index=False)
    summary = comparison.groupby(["service", "model"], as_index=False).agg(
        folds=("split", "size"), mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"),
        mean_mase=("mase", "mean"), mean_log_rmse=("log_rmse", "mean"))
    summary.to_csv(out / "section2_summary.csv", index=False)
    config = {
        "services": list(services), "splits": [asdict(s) for s in splits], "alphas": alphas.tolist(),
        "selection_fingerprints": fingerprints,
        "source_manifests": sources, "baseline_dir": str(baseline_dir) if baseline_dir else None,
        "model_input_policy": input_policy_metadata(), "service_input_policies": input_policies,
        "source_feature_sets_sha256": hashlib.sha256((Path(feature_dir) / "feature_sets.json").read_bytes()).hexdigest(),
        "model_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "selection": "One alpha per service by equal-fold mean count MAE; these are tuning scores, not independent test scores.",
        "scaling": "All encoded columns have unit training standard deviation; intercept unpenalized.",
        "solver": "sklearn.linear_model.lasso_path; equivalent quadratic objective from centered sufficient statistics of ALL training rows; KKT residual <=1e-3*alpha+1e-8 required.",
        "timing": "shared_path_fit_seconds fits all alphas together; it is not per-alpha training time. Gram memory is not peak process memory.",
        "test_2024_evaluated": False, "diagnostics": diagnostics,
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2))
    return candidate_table, selected_table, summary


def evaluate_lasso_2024(selection_dir, feature_dir="features_v2",
                        output_dir="results/lasso_final_2024", services=("yellow", "fhvhv"),
                        *, evaluate_2024=False):
    """Freeze validation-selected alpha, refit on eligible 2023 rows, test 2024.

    Explicit opt-in prevents ordinary notebook execution from reading held-out
    outcomes. This function never searches alpha or uses test outcomes to fit
    preprocessing, coefficients, MASE scales, or group thresholds. Earlier
    observed test-period history is allowed for rolling one-hour-ahead inputs.
    """
    if not evaluate_2024:
        raise ValueError("Set evaluate_2024=True only for the frozen final-test protocol.")
    selection_dir, feature_dir, out = Path(selection_dir), Path(feature_dir), Path(output_dir)
    services = tuple(services)
    if not services or len(services) != len(set(services)):
        raise ValueError("Supply unique, nonempty service names.")
    selection_config = json.loads((selection_dir / "run_config.json").read_text())
    selected_path = selection_dir / "selected_alphas.csv"
    choices = pd.read_csv(selected_path)
    if selection_config.get("test_2024_evaluated") is not False:
        raise ValueError("Alpha selection must come from a validation-only run.")
    if selection_config.get("splits") != [asdict(split) for split in VALIDATION_SPLITS]:
        raise ValueError("Final evaluation requires the complete five canonical validation folds.")
    if not all(service in selection_config.get("selection_fingerprints", {}) for service in services):
        raise ValueError("Missing selection fingerprints; rerun 2023 validation first.")
    if selection_config.get("model_input_policy") != input_policy_metadata():
        raise ValueError("Selection input policy is stale; rerun 2023 validation first.")
    feature_hash = hashlib.sha256((feature_dir / "feature_sets.json").read_bytes()).hexdigest()
    if feature_hash != selection_config["source_feature_sets_sha256"]:
        raise ValueError("Feature lists changed after alpha selection.")
    fixed_alphas = {}
    for service in services:
        rows = choices.loc[choices.service == service]
        if service not in selection_config["services"] or len(rows) != 1:
            raise ValueError(f"Expected one validation-selected alpha for {service}.")
        alpha = float(rows.selected_alpha.iloc[0])
        if (not np.isfinite(alpha) or alpha <= 0 or not np.isclose(
                selection_config["alphas"], alpha, rtol=1e-12, atol=0).any()):
            raise ValueError(f"Invalid frozen alpha for {service}: {alpha}")
        fixed_alphas[service] = alpha
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new final-test output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        metrics, breakdowns, sources, policies = [], [], {}, {}
        for service in services:
            frame, columns, target, key, manifest = load_inputs(
                feature_dir, service, end_exclusive=FINAL_SPLIT.eval_end)
            fingerprint = selection_fingerprint(frame, columns, target, service, VALIDATION_SPLITS)
            if fingerprint != selection_config["selection_fingerprints"][service]:
                raise ValueError("Selection-era inputs changed after alpha selection; rerun 2023 validation.")
            train, test = split_frames(frame, FINAL_SPLIT)
            required = set(pd.period_range("2023-01", "2023-12", freq="M"))
            if not required.issubset(set(train.hour.dt.to_period("M"))):
                raise ValueError("Final refit requires eligible data from all twelve 2023 months.")
            alpha = fixed_alphas[service]
            # Exactly ONE stored alpha: no grid search, even if test scores are poor.
            model = fit_lasso_path(train, columns, target, [alpha])
            statistics = training_statistics(train, service)
            start = time.perf_counter()
            design = transformed(model, test, columns)
            logs, counts = predict_at(model, design, 0)
            predict_seconds = time.perf_counter() - start
            pred = prediction_frame(test, service, target, logs, counts, statistics)
            meta = {"service": service, "feature_set": key, "split": FINAL_SPLIT.name,
                    "model": "lasso", "alpha": alpha, "train_rows": len(train),
                    "train_first_hour": str(train.hour.min()), "train_last_hour": str(train.hour.max()),
                    "eval_first_hour": str(test.hour.min()), "eval_last_hour": str(test.hour.max()),
                    "fit_seconds": model["fit_seconds"], "predict_seconds": predict_seconds,
                    "kkt_residual": model["kkt_residuals"][0],
                    "nonzero_coefficients": int((np.abs(model["coefficients"][0]) > 1e-9).sum())}
            metrics.append({**meta, **score(pred)})
            folder = staging / service / FINAL_SPLIT.name
            folder.mkdir(parents=True, exist_ok=True)
            pred.to_parquet(folder / "lasso_predictions.parquet", index=False)
            pd.DataFrame({"feature": model["feature_names"], "coefficient": model["coefficients"][0]}).to_csv(
                folder / "selected_coefficients.csv", index=False)
            joblib.dump({"encoder": model["encoder"], "scaler": model["scaler"], "columns": columns,
                         "alpha": alpha, "coefficient": model["coefficients"][0],
                         "intercept": float(model["intercepts"][0]), "target": target,
                         "training_period": ["2023-01-01", "2024-01-01"]}, folder / "lasso_model.joblib")
            pred["month"] = pred.hour.dt.month
            for dimension in ("borough", "hour_of_day", "demand_level", "busy", "month"):
                for group, part in pred.groupby(dimension, observed=True, sort=False):
                    breakdowns.append({"service": service, "split": FINAL_SPLIT.name, "model": "lasso",
                                       "dimension": dimension, "group": str(group), **score(part)})
            sources[service], policies[service] = manifest, frame.attrs["input_policy"]
            del model, design, frame, train, test, pred
        metrics, breakdowns = pd.DataFrame(metrics), pd.DataFrame(breakdowns)
        metrics.to_csv(staging / "metrics.csv", index=False)
        breakdowns.to_csv(staging / "error_breakdowns.csv", index=False)
        config = {
            "run_type": "fixed_alpha_final_test", "services": list(services),
            "split": asdict(FINAL_SPLIT), "fixed_alphas": fixed_alphas,
            "selection_dir": str(selection_dir),
            "selection_fingerprints": selection_config["selection_fingerprints"],
            "selection_file_sha256": hashlib.sha256(selected_path.read_bytes()).hexdigest(),
            "source_feature_sets_sha256": feature_hash, "source_manifests": sources,
            "model_input_policy": input_policy_metadata(), "service_input_policies": policies,
            "alpha_search_performed": False, "test_2024_evaluated": True,
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "model_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "forecast_protocol": "Rolling one-hour-ahead; earlier observed test history is available.",
            "metrics": "Pooled retained 2024 rows, not an average of validation/monthly metrics; training-only MASE scales and group thresholds.",
        }
        (staging / "run_config.json").write_text(json.dumps(config, indent=2))
        os.replace(staging, out)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return metrics, breakdowns
