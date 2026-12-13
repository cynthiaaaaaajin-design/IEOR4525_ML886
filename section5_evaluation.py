"""Compare published validation scores and, when shared, keyed predictions.

No training, downloads, or 2024 evaluation. See section5/README.md for the
distinction between published summaries and independently aligned predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SERVICES = ("yellow", "fhvhv")
SPLITS = tuple(f"val_2023_{month:02d}" for month in range(7, 12))
MODELS = ("historical_mean", "linear_regression", "lasso", "random_forest", "xgboost")
LABELS = dict(zip(MODELS, ("Historical mean", "OLS", "Lasso", "Random Forest (tuned)", "XGBoost (tuned)")))
XGB = {"yellow": "xgboost_tuned_trial_020", "fhvhv": "xgboost_tuned_trial_021"}
METRICS = ("mae", "rmse", "mase")
KEY = ["zone", "hour"]
REQUIRED = KEY + ["borough", "actual_count", "pred_count", "mase_scale", "demand_level", "busy"]
SOURCE_FILES = {
    "baselines": "section2_results/validation/baselines/metrics.csv",
    "lasso": "section2_results/validation/lasso/selected_lasso_metrics.csv",
    "trees": "sections_3_4_results/untuned/metrics.csv",
    "rf_tuned": "sections_3_4_results/random_forest_tuning/metrics.csv",
    "tuned": "sections_3_4_results/xgboost_tuning/metrics.csv",
    "breakdowns": "section2_results/pooled_error_breakdowns.csv",
}
CONFIG_FILES = (
    "section2_results/validation/baselines/run_config.json",
    "section2_results/validation/lasso/run_config.json",
    "sections_3_4_results/untuned/run_config.json",
    "sections_3_4_results/xgboost_tuning/run_config.json",
)


def source_model(service, model):
    return XGB[service] if model == "xgboost" else ("random_forest_tuned" if model == "random_forest" else model)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def equal_fold_summary(folds):
    """Equal-month headline metrics, not pooled errors or confidence intervals."""
    grouped = folds.groupby(["service", "model"], observed=True)
    result = grouped[list(METRICS)].mean()
    result["folds"] = grouped.size()
    result["n"] = grouped.n.sum()
    result["mae_fold_sd"] = grouped.mae.std()
    result["mase_coverage"] = grouped.mase_n.sum() / result.n
    result["mae_rank"] = result.groupby(level="service").mae.rank(method="min")
    return result.reset_index()


def load_published(root=ROOT):
    """Check metadata compatibility; counts alone cannot establish key identity."""
    root = Path(root)
    tables = {name: pd.read_csv(root / path) for name, path in SOURCE_FILES.items()}
    configs = [json.loads((root / path).read_text()) for path in CONFIG_FILES]
    versions = {c["model_input_policy"]["version"] for c in configs}
    if versions != {"v4_shared_quality_flags_cyclic_month"}:
        raise ValueError("Published runs do not share the current v4 input policy.")
    schedules = [
        [(s["name"], *(str(pd.Timestamp(s[k])) for k in ("train_end", "eval_start", "eval_end")))
         for s in c["splits"]] for c in configs
    ]
    if any(s != schedules[0] for s in schedules[1:]):
        raise ValueError("Published training/validation schedules differ.")
    for service in SERVICES:
        if (configs[0]["input_fingerprints"][service]["sha256"] !=
                configs[1]["selection_fingerprints"][service]["sha256"]):
            raise ValueError("Baseline and Lasso selection fingerprints differ.")
    primary = pd.concat([
        tables["baselines"].query("model in ['historical_mean', 'linear_regression']"),
        tables["lasso"], tables["rf_tuned"],
        tables["tuned"].loc[tables["tuned"].apply(lambda r: r.model == XGB.get(r.service), axis=1)],
    ], ignore_index=True)
    primary["source_model"] = primary.model
    primary["model"] = primary.model.replace({**{v: "xgboost" for v in XGB.values()}, "random_forest_tuned": "random_forest"})
    expected = {(s, f, m) for s in SERVICES for f in SPLITS for m in MODELS}
    keys = list(primary[["service", "split", "model"]].itertuples(index=False, name=None))
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Need exactly five models on all five folds for both services.")
    for col in ("n", "train_rows", "train_last_hour", "eval_first_hour", "eval_last_hour", "feature_set", "mase_n"):
        if (primary.groupby(["service", "split"])[col].nunique(dropna=False) != 1).any():
            raise ValueError(f"Published comparison metadata differs: {col}")
    if not np.isfinite(primary[list(METRICS)].to_numpy()).all():
        raise ValueError("Nonfinite published headline metrics.")
    audit = primary[["service", "split", "model", "source_model", "n", "train_rows",
                     "eval_first_hour", "eval_last_hour", "feature_set"]].copy()
    audit["metadata_matches"] = True
    audit["all_five_key_identity_verified"] = False
    variants = pd.concat([tables["trees"].query("model == 'xgboost'"), tables["tuned"]], ignore_index=True)
    breakdowns = tables["breakdowns"].loc[tables["breakdowns"].model.isin(MODELS[:3])].copy()
    return primary, variants, audit, breakdowns


def score_rows(frame):
    error = frame.pred_count.to_numpy(float) - frame.actual_count.to_numpy(float)
    scale = frame.mase_scale.to_numpy(float)
    valid = np.isfinite(scale) & (scale > 0)
    return {"n": len(frame), "mae": np.abs(error).mean(), "rmse": np.sqrt(np.square(error).mean()),
            "mase": (np.abs(error[valid]) / scale[valid]).mean() if valid.any() else np.nan,
            "mase_n": int(valid.sum()), "mase_coverage": valid.mean(),
            "mean_actual": frame.actual_count.mean(), "bias": error.mean(),
            "underprediction_rate": (error < 0).mean()}


def pool_metrics(folds, keys):
    """Pool sufficient statistics correctly (never average RMSE directly)."""
    rows = []
    for key, part in folds.groupby(keys, observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        n, mn = part.n.sum(), part.mase_n.sum()
        row = dict(zip(keys, key))
        row.update(n=int(n), mae=(part.mae * part.n).sum() / n,
                   rmse=np.sqrt((part.rmse ** 2 * part.n).sum() / n),
                   mase=(part.mase.fillna(0) * part.mase_n).sum() / mn if mn else np.nan,
                   mase_n=int(mn), mase_coverage=mn / n, folds=part.split.nunique())
        for col in ("mean_actual", "bias", "underprediction_rate"):
            row[col] = (part[col] * part.n).sum() / n
        rows.append(row)
    return pd.DataFrame(rows)


def validate_predictions(frame, split):
    if split not in SPLITS:
        raise ValueError("Only July–November 2023 validation splits are supported.")
    missing = set(REQUIRED) - set(frame)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    p = frame[REQUIRED].copy()
    if p.empty or p[KEY + ["borough", "demand_level", "busy"]].isna().any().any():
        raise ValueError("Empty predictions or missing keys/group labels.")
    p["hour"] = pd.to_datetime(p.hour, errors="raise")
    if p.hour.dt.tz is not None or not p.hour.eq(p.hour.dt.floor("h")).all():
        raise ValueError("Use naive New York local-clock whole hours, as in the shared export.")
    month = int(split.rsplit("_", 1)[-1])
    if split not in SPLITS or not ((p.hour.dt.year == 2023) & (p.hour.dt.month == month)).all():
        raise ValueError("Predictions must belong to their July–November 2023 fold; no 2024 inputs.")
    zone = pd.to_numeric(p.zone, errors="raise")
    if not np.isfinite(zone).all() or not (zone == np.floor(zone)).all():
        raise ValueError("Zone identifiers must be finite integers.")
    p["zone"] = zone.astype(int)
    if p.duplicated(KEY).any():
        raise ValueError("Duplicate zone/hour prediction keys.")
    for col in ("actual_count", "pred_count"):
        p[col] = pd.to_numeric(p[col], errors="raise")
        if not np.isfinite(p[col]).all() or (p[col] < 0).any():
            raise ValueError(f"{col} must contain finite nonnegative counts.")
    p["mase_scale"] = pd.to_numeric(p.mase_scale, errors="raise")
    if np.isinf(p.mase_scale).any() or (p.mase_scale.dropna() < 0).any():
        raise ValueError("MASE scales must be nonnegative or missing.")
    if not p.demand_level.isin(["low", "medium", "high", "unseen_zone"]).all():
        raise ValueError("Unknown demand level; use the project's training-zone terciles.")
    busy = p.busy.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if busy.isna().any():
        raise ValueError("busy must contain Boolean values.")
    p["busy"] = busy.astype(bool)
    return p.set_index(KEY).sort_index()


def align_predictions(frames, allow_intersection=False):
    """Fail on missing keys by default; never silently compare unequal samples."""
    common = frames[MODELS[0]].index
    for model in MODELS[1:]:
        common = common.intersection(frames[model].index)
    if not len(common):
        raise ValueError("No common prediction keys.")
    coverage = []
    for model in MODELS:
        n = len(frames[model])
        coverage.append({"model": model, "original_n": n, "common_n": len(common),
                         "dropped_n": n - len(common), "retained_fraction": len(common) / n})
    if not allow_intersection and any(r["dropped_n"] for r in coverage):
        raise ValueError("Prediction key sets differ. Investigate or explicitly use --allow-intersection.")
    # Check conflicting actuals/metadata even on keys outside the five-way intersection.
    for i, model in enumerate(MODELS):
        for other in MODELS[i + 1:]:
            overlap = frames[model].index.intersection(frames[other].index)
            left, right = frames[model].loc[overlap], frames[other].loc[overlap]
            for col in ("actual_count", "mase_scale", "borough", "demand_level", "busy"):
                if col in ("actual_count", "mase_scale"):
                    same = np.allclose(left[col], right[col], rtol=1e-7, atol=1e-8, equal_nan=True)
                else:
                    same = left[col].equals(right[col])
                if not same:
                    raise ValueError(f"Conflicting {col}: {model} vs {other}.")
    return {m: frames[m].loc[common].reset_index() for m in MODELS}, coverage


def zone_busy_thresholds(features, service, split):
    """Fold-specific q95 from training only; future demand cannot move it."""
    if split not in SPLITS:
        raise ValueError("Unknown validation split.")
    cutoff = pd.Timestamp(2023, int(split[-2:]), 1)
    train = features.loc[(features.hour >= "2023-01-01") & (features.hour < cutoff)]
    if train.empty:
        raise ValueError("No eligible training data for zone-relative thresholds.")
    return train.groupby("zone", observed=True)[f"{service}_pickups"].quantile(.95)


def analyze_predictions(manifest_path, output, allow_intersection=False, feature_dir=None):
    """Process one service/month at a time to bound full-data memory use."""
    manifest_path, output = Path(manifest_path), Path(output)
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["predictions"]
    services = manifest["services"]
    if not services or len(services) != len(set(services)) or not set(services).issubset(SERVICES):
        raise ValueError("Select one or both supported services without duplicates.")
    expected = {(s, f, m) for s in services for f in SPLITS for m in MODELS}
    indexed = {(e["service"], e["split"], e["model"]): e for e in entries}
    if len(indexed) != len(entries) or set(indexed) != expected:
        raise ValueError("Manifest requires exactly five models on all five folds per selected service.")
    fold_rows, group_rows, coverage, sources, curves, thresholds = [], [], [], [], [], []
    for service in services:
        features = None
        if feature_dir is not None:
            from baseline_models import load_inputs
            features, _, _, _, _ = load_inputs(feature_dir, service, end_exclusive="2023-12-01")
        for split in SPLITS:
            frames = {}
            for model in MODELS:
                entry = indexed[service, split, model]
                expected_source = source_model(service, model)
                if entry.get("source_model") != expected_source:
                    raise ValueError(f"Unexpected model version for {service}/{model}: expected {expected_source}")
                path = (manifest_path.parent / entry["path"]).resolve()
                frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
                frames[model] = validate_predictions(frame, split)
                sources.append({"service": service, "split": split, "model": model,
                                "source_model": expected_source, "file": path.name, "sha256": digest(path)})
            aligned, counts = align_predictions(frames, allow_intersection)
            coverage.extend({"service": service, "split": split, **r} for r in counts)
            zone_q95 = None
            if features is not None:
                cutoff = pd.Timestamp(2023, int(split[-2:]), 1)
                zone_q95 = zone_busy_thresholds(features, service, split)
                thresholds.extend({"service": service, "split": split, "zone": int(z),
                                   "training_end_exclusive": str(cutoff), "q95": float(q),
                                   "eligible": bool(q > 0)} for z, q in zone_q95.items())
                # Confirm that optional feature inputs match the evaluated outcomes.
                reference = aligned[MODELS[0]].set_index(KEY)
                actual = features.set_index(KEY)[f"{service}_pickups"].reindex(reference.index)
                if not np.allclose(actual, reference.actual_count, rtol=1e-7, atol=1e-8):
                    raise ValueError("Optional feature inputs do not match validation outcomes/keys.")
            for model, pred in aligned.items():
                meta = {"service": service, "split": split, "model": model}
                fold_rows.append({**meta, **score_rows(pred)})
                pred["hour_of_day"] = pred.hour.dt.hour
                pred["day_type"] = np.where(pred.hour.dt.dayofweek < 5, "weekday", "weekend")
                dimensions = ["borough", "hour_of_day", "day_type", "demand_level", "busy"]
                if zone_q95 is not None:
                    q = pred.zone.map(zone_q95)
                    pred["zone_relative_busy"] = np.where(q.isna() | (q <= 0), "ineligible",
                                                         np.where(pred.actual_count > q, "busy", "not_busy"))
                    dimensions.append("zone_relative_busy")
                for dimension in dimensions:
                    for group, part in pred.groupby(dimension, observed=True):
                        group_rows.append({**meta, "dimension": dimension, "group": str(group), **score_rows(part)})
                rush = pred.loc[pred.borough.eq("Manhattan") & pred.day_type.eq("weekday")
                                & pred.hour_of_day.between(16, 19)]
                if not rush.empty:
                    group_rows.append({**meta, "dimension": "case", "group": "Manhattan weekday 16:00–19:59",
                                       **score_rows(rush)})
                # Fixed illustrative window, selected independently of model errors.
                example = pred.loc[pred.zone.eq(161) & pred.hour.between("2023-07-10", "2023-07-16 23:00:00")]
                if not example.empty:
                    curves.append(example.assign(**meta)[["service", "model", "zone", "hour", "actual_count", "pred_count"]])
            del frames, aligned
        del features
    folds, groups = pd.DataFrame(fold_rows), pd.DataFrame(group_rows)
    pooled = pool_metrics(groups, ["service", "model", "dimension", "group"])
    for name, table in {
        "aligned_fold_metrics": folds, "aligned_equal_fold": equal_fold_summary(folds),
        "alignment_coverage": pd.DataFrame(coverage), "aligned_group_folds": groups,
        "aligned_group_pooled": pooled,
        "aligned_overall_pooled": pool_metrics(folds, ["service", "model"]),
        "manhattan_evening_pooled": pooled.loc[pooled.dimension.eq("case")],
    }.items():
        table.to_csv(output / f"{name}.csv", index=False)
    if curves:
        pd.concat(curves).to_csv(output / "fixed_forecast_example.csv", index=False)
    if thresholds:
        pd.DataFrame(thresholds).to_csv(output / "zone_busy_thresholds.csv", index=False)
    (output / "prediction_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    return folds, pooled


def plot_comparison(summary, folds, output, prefix="published"):
    import matplotlib.pyplot as plt
    colors = ["#64748b", "#2563eb", "#7c3aed", "#d97706", "#059669"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for i, service in enumerate(SERVICES):
        part = summary.loc[summary.service.eq(service)].set_index("model").reindex(MODELS)
        for j, metric in enumerate(METRICS):
            ax = axes[i, j]
            ax.barh([LABELS[m] for m in MODELS], part[metric], color=colors)
            ax.invert_yaxis()
            ax.set_title(f"{service.upper()} · {metric.upper()}")
            ax.set_xlabel("Pickups per zone-hour" if metric != "mase" else "Training-seasonal scaled error")
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("2023 validation · equal weight per month · lower is better\n"
                 + ("Published scores; five-model key identity not yet verified" if prefix == "published"
                    else "Recomputed on aligned prediction keys"), fontsize=12)
    fig.savefig(output / f"{prefix}_model_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, service in zip(axes, SERVICES):
        for model, color in zip(MODELS, colors):
            part = folds.loc[folds.service.eq(service) & folds.model.eq(model)].sort_values("split")
            ax.plot(part.split.str[-2:], part.mae, marker="o", label=LABELS[model], color=color,
                    linestyle="--" if model == "lasso" else "-")
        ax.set(title=service.upper(), xlabel="2023 validation month", ylabel="MAE (pickups per zone-hour)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].legend(fontsize=8)
    fig.suptitle("Monthly stability · OLS and Lasso nearly overlap")
    fig.savefig(output / f"{prefix}_monthly_mae.png", dpi=160)
    plt.close(fig)


def plot_groups(groups, output, prefix="published_linear"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for i, service in enumerate(SERVICES):
        for j, dimension in enumerate(("borough", "hour_of_day", "demand_level")):
            part = groups.loc[groups.service.eq(service) & groups.dimension.eq(dimension)].copy()
            if part.empty:
                axes[i, j].set_visible(False)
                continue
            if dimension == "hour_of_day":
                part["group"] = part.group.astype(int)
            pivot = part.pivot(index="group", columns="model", values="mae")
            pivot = pivot.reindex(columns=[m for m in MODELS if m in pivot.columns])
            if dimension == "demand_level":
                pivot = pivot.reindex([x for x in ("low", "medium", "high", "unseen_zone") if x in pivot.index])
            pivot = pivot.rename(columns=LABELS)
            palette = {LABELS[m]: c for m, c in zip(MODELS, ["#64748b", "#2563eb", "#7c3aed", "#d97706", "#059669"])}
            pivot.plot(ax=axes[i, j], kind="line" if dimension == "hour_of_day" else "bar", legend=False,
                       color=[palette[c] for c in pivot.columns])
            if dimension == "hour_of_day":
                for line in axes[i, j].lines:
                    if line.get_label() == "Lasso":
                        line.set_linestyle("--")
            axes[i, j].set(title=f"{service.upper()} · {dimension}", ylabel="Pooled MAE", xlabel="")
            axes[i, j].tick_params(axis="x", labelrotation=30 if dimension == "borough" else 0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, fontsize=9)
    heading = "Pooled 2024 test errors" if prefix == "final_2024" else "Pooled validation errors"
    evidence = ("Published final group summaries; upstream key verification" if prefix == "final_2024"
                else "Five models on aligned prediction keys")
    fig.suptitle(heading + " · training-zone demand levels\n" +
                 ("Only the three Section 2 models have published group results" if prefix == "published_linear"
                  else evidence))
    fig.savefig(output / f"{prefix}_group_errors.png", dpi=160)
    plt.close(fig)


def plot_cases(pooled, output):
    import matplotlib.pyplot as plt
    rush = pooled.loc[pooled.dimension.eq("case")]
    if not rush.empty:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for i, service in enumerate(SERVICES):
            part = rush.loc[rush.service.eq(service)].set_index("model").reindex(MODELS)
            for j, metric in enumerate(("mae", "bias")):
                axes[i, j].barh([LABELS[m] for m in MODELS], part[metric], color="#2563eb")
                axes[i, j].invert_yaxis()
                axes[i, j].axvline(0, color="black", linewidth=.7)
                axes[i, j].set(title=f"{service.upper()} · {metric.upper()}", xlabel="Pickups per zone-hour")
        fig.suptitle("Manhattan · weekdays 16:00–19:59\nPositive bias = overprediction; negative bias = underprediction")
        fig.savefig(output / "manhattan_evening.png", dpi=160)
        plt.close(fig)
    path = output / "fixed_forecast_example.csv"
    if path.exists():
        curves = pd.read_csv(path, parse_dates=["hour"])
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), layout="constrained")
        hours = pd.date_range("2023-07-10", "2023-07-16 23:00", freq="h")
        for ax, service in zip(axes, SERVICES):
            part = curves.loc[curves.service.eq(service)]
            actual = part.drop_duplicates("hour").set_index("hour").actual_count.reindex(hours)
            ax.plot(hours, actual, label="Actual", color="black", linewidth=2)
            for model in MODELS:
                series = part.loc[part.model.eq(model)].set_index("hour").pred_count.reindex(hours)
                ax.plot(hours, series, label=LABELS[model], alpha=.8,
                        linestyle="--" if model == "lasso" else "-")
            ax.set(title=service.upper(), ylabel="Pickups", xlabel="New York local time")
        axes[0].legend(ncol=3, fontsize=8)
        fig.suptitle("Fixed illustration: zone 161, July 10–16, 2023\nNot selected as a busy event; missing hours remain gaps")
        fig.savefig(output / "fixed_forecast_example.png", dpi=160)
        plt.close(fig)


def _run(output, root=ROOT, predictions=None, allow_intersection=False, feature_dir=None):
    output, root = Path(output), Path(root)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    primary, variants, audit, groups = load_published(root)
    output.mkdir(parents=True)
    summary = equal_fold_summary(primary)
    for name, table in {"published_fold_metrics": primary, "published_equal_fold": summary,
                        "published_metadata_audit": audit, "xgboost_variants_equal_fold": equal_fold_summary(variants),
                        "published_linear_group_errors": groups}.items():
        table.to_csv(output / f"{name}.csv", index=False)
    plot_comparison(summary, primary, output)
    plot_groups(groups, output)
    state = {
        "scope": "2023 validation only; no training or 2024 evaluation",
        "primary_models": {s: {m: source_model(s, m) for m in MODELS} for s in SERVICES},
        "selection": "Existing MAE-leading XGBoost shortlist; not a newly selected independent test winner",
        "aggregation": "Headlines: equal-fold means. Group tables: pooled retained rows.",
        "published_row_identity_verified": False,
        "prediction_analysis_completed": False,
        "demand_level": "Terciles of zone mean demand in each training fold, not instantaneous demand bins",
        "busy": "Actual demand > service-wide training 95th percentile; not a zone-relative anomaly",
        "zone_relative_busy": "Optional: actual demand > zone training q95; q95<=0/unseen zones excluded",
        "allow_intersection": allow_intersection,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "analysis_code_sha256": digest(Path(__file__)),
        "sources": {p: digest(root / p) for p in (*SOURCE_FILES.values(), *CONFIG_FILES)},
    }
    if predictions is not None:
        folds, pooled = analyze_predictions(predictions, output, allow_intersection, feature_dir)
        plot_comparison(equal_fold_summary(folds), folds, output, "aligned")
        plot_groups(pooled, output, "aligned")
        plot_cases(pooled, output)
        comparison = folds.merge(primary[["service", "split", "model", "n", *METRICS]],
                                 on=["service", "split", "model"], suffixes=("_recomputed", "_published"), validate="one_to_one")
        comparison["same_published_n"] = comparison.n_recomputed.eq(comparison.n_published)
        for metric in METRICS:
            comparison[f"{metric}_difference"] = comparison[f"{metric}_recomputed"] - comparison[f"{metric}_published"]
        comparison.to_csv(output / "prediction_vs_published.csv", index=False)
        state["prediction_analysis_completed"] = True
        state["aligned_key_identity_verified"] = True
        retained = pd.read_csv(output / "alignment_coverage.csv")
        state["alignment_required_no_exclusions"] = bool(retained.dropped_n.eq(0).all())
        rf_config = root / "sections_3_4_results/random_forest_tuning/run_config.json"
        state["frozen_rf_config_sha256"] = digest(rf_config)
        state["prediction_manifest_sha256"] = digest(predictions)
        if feature_dir is not None:
            state["threshold_feature_hashes"] = {name: digest(Path(feature_dir) / name) for name in
                                                ("features.parquet", "feature_sets.json", "feature_manifest.json")}
    (output / "run_config.json").write_text(json.dumps(state, indent=2) + "\n")
    return summary


def run(output, root=ROOT, predictions=None, allow_intersection=False, feature_dir=None):
    """Publish only a successful analysis; preserve all existing result folders."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".section5-", dir=output.parent))
    try:
        summary = _run(staging / "report", root, predictions, allow_intersection, feature_dir)
        os.rename(staging / "report", output)
        return summary
    finally:
        shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prediction-manifest", type=Path)
    parser.add_argument("--allow-intersection", action="store_true")
    parser.add_argument("--feature-dir", type=Path, help="Optional matching features for training-only zone q95")
    args = parser.parse_args()
    if args.feature_dir and not args.prediction_manifest:
        parser.error("--feature-dir requires --prediction-manifest")
    print(run(args.output_dir, predictions=args.prediction_manifest,
              allow_intersection=args.allow_intersection, feature_dir=args.feature_dir).to_string(index=False))


if __name__ == "__main__":
    main()
