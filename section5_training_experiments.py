"""Compare cross-service features, feature groups, and training history on 2023 folds."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_models import VALIDATION_SPLITS, load_inputs, score, split_frames, training_statistics
from model_input_policy import valid_model_rows
from tree_models import BASELINE_PARAMS, encode

SERVICES = {"yellow": "fhvhv", "fhvhv": "yellow"}
SPLITS = {split.name: split for split in VALIDATION_SPLITS}
MODEL = "xgboost"
RECENT_MONTHS = (1, 3)
MATCHED_RECENT_MONTHS = 3
SAMPLE_PERCENTAGES = (25, 50, 75)
SAMPLE_SEEDS = (42, 123, 2026)
TUNING_RESULTS = Path(__file__).resolve().parent / "sections_3_4_results" / "xgboost_tuning"
METRICS = ["mae", "rmse", "mase", "fit_seconds"]
CROSS_SERVICE_GROUPS = {
    "pickup_demand": (
        "lag1", "lag2", "lag3", "lag24", "lag168", "roll3", "roll24", "roll168",
        "samehour_4wk", "trend3", "nbr_lag1", "nbr_roll3",
    ),
    "dropoffs": ("drop_lag1", "drop_sum3"),
    "trip_duration": ("dur_lag1", "city_dur_lag1"),
}


def load_common_rows(feature_dir, service, end_exclusive):
    base_key = f"{service}_base"
    combined_key = f"{service}_plus_{SERVICES[service]}"
    frame, combined, target, _, manifest = load_inputs(
        feature_dir, service, feature_key=combined_key, end_exclusive=end_exclusive
    )
    sets = json.loads((feature_dir / "feature_sets.json").read_text())
    base = sets[base_key]
    exported_flags = manifest.get("quality_flags", {})
    if not all(exported_flags.get(key) for key in (base_key, combined_key)):
        raise ValueError("Both feature sets must use the shared quality-flag policy.")
    if (len(base) != 29 or len(combined) != 45 or len(set(base)) != len(base)
            or not {"month_sin", "month_cos"}.issubset(base)
            or "month" in combined or not set(base) < set(combined)):
        raise ValueError("Expected the shared v4 base and cross-service feature lists.")
    # load_inputs verifies and applies the stored combined flag. Apply the base
    # policy to those rows so both fits and their holdout use the intersection.
    frame = frame.loc[valid_model_rows(frame.hour, service, base)]
    return frame, target, {base_key: base, combined_key: combined}


def fit_and_score(train, evaluation, columns, target, reference, params):
    from xgboost import XGBRegressor

    start = time.perf_counter()
    train_x, eval_x = encode(train, evaluation, columns, MODEL)
    encoding_seconds = time.perf_counter() - start
    estimator = XGBRegressor(**params)
    start = time.perf_counter()
    estimator.fit(train_x, train[target])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    pred_log = np.maximum(estimator.predict(eval_x).astype(np.float64), 0)
    predict_seconds = time.perf_counter() - start
    with np.errstate(over="raise", invalid="raise"):
        pred_count = np.expm1(pred_log)
    if not np.isfinite(pred_count).all():
        raise ValueError("Model produced nonfinite pickup predictions.")
    return {
        **score(reference.assign(pred_log=pred_log, pred_count=pred_count)),
        "encoding_seconds": encoding_seconds,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    }


def ablation_variants(service, base, combined):
    other = SERVICES[service]
    groups = {
        name: {f"{other}_{suffix}" for suffix in suffixes}
        for name, suffixes in CROSS_SERVICE_GROUPS.items()
    }
    if set().union(*groups.values()) != set(combined) - set(base):
        raise ValueError(f"Unexpected cross-service predictors for {service}.")
    variants = {}
    for name, group in groups.items():
        variants[f"add_{name}"] = [column for column in combined if column in group or column in base]
        variants[f"drop_{name}"] = [column for column in combined if column not in group]
    return variants


def sample_variants(train, base_key, full_months):
    """Use nested subsets within each month and hour of day, after the time split."""
    yield "own_full", base_key, full_months, train, {"sample_percent": 100, "sample_seed": None}
    strata = [train.hour.dt.month.to_numpy(), train.hour_of_day.to_numpy()]
    sizes = train.groupby(strata, sort=False)["hour"].transform("size").to_numpy()
    for seed in SAMPLE_SEEDS:
        shuffled = np.random.default_rng(seed).permutation(len(train))
        groups = [values[shuffled] for values in strata]
        ranks = train.iloc[shuffled].groupby(groups, sort=False).cumcount().to_numpy()
        for percent in SAMPLE_PERCENTAGES:
            limit = sizes[shuffled] * percent // 100
            selected = np.sort(shuffled[ranks < limit])
            yield (
                f"sample_{percent}", base_key, full_months, train.iloc[selected],
                {"sample_percent": percent, "sample_seed": seed},
            )


def matched_history_variants(train, base_key, cutoff, full_months):
    """Match the recent window's row count and hour-of-day mix over a broader period."""
    recent = train.loc[train.hour >= cutoff - pd.DateOffset(months=MATCHED_RECENT_MONTHS)]
    yield "recent_3m", base_key, MATCHED_RECENT_MONTHS, recent, {"sample_seed": None}
    recent_counts = recent.groupby("hour_of_day").size()
    strata = pd.DataFrame({
        "month": train.hour.dt.month.to_numpy(),
        "hour_of_day": train.hour_of_day.to_numpy(),
    })
    allocation = []
    for hour, positions in strata.groupby("hour_of_day", sort=True).indices.items():
        by_month = strata.iloc[positions].groupby("month", sort=True).indices
        pools = [positions[indices] for indices in by_month.values()]
        sizes = np.array([len(pool) for pool in pools])
        # Largest-remainder rounding preserves the exact hour-of-day quota.
        quota, remainder = np.divmod(sizes * int(recent_counts.get(hour, 0)), sizes.sum())
        shortfall = int(recent_counts.get(hour, 0)) - quota.sum()
        quota[np.argsort(-remainder, kind="stable")[:shortfall]] += 1
        allocation.extend(zip(pools, quota))

    for seed in SAMPLE_SEEDS:
        rng = np.random.default_rng(seed)
        indices = [rng.choice(pool, size=count, replace=False) for pool, count in allocation]
        broader = train.iloc[np.sort(np.concatenate(indices))]
        if not broader.groupby("hour_of_day").size().equals(recent_counts):
            raise ValueError("Broader sample does not match the recent hour-of-day counts.")
        yield "broad_matched", base_key, full_months, broader, {"sample_seed": seed}


def tuned_yellow_parameters():
    """Freeze the team's MAE-selected Yellow candidate and recorded per-fold rounds."""
    config = json.loads((TUNING_RESULTS / "run_config.json").read_text())
    selected, = (row for row in config["shortlist"] if row["service"] == "yellow" and "mae" in row["best_for"])
    fits = pd.read_csv(TUNING_RESULTS / "all_candidate_fold_metrics.csv")
    matches = fits.loc[fits.service.eq("yellow") & fits.model.eq(selected["model"])]
    rounds = matches.set_index("split", verify_integrity=True)["best_rounds"]
    if set(rounds.index) != set(SPLITS) or (rounds <= 0).any():
        raise ValueError("Missing tuned boosting rounds for the shared validation folds.")
    return selected, {split: int(count) for split, count in rounds.items()}


def run_service(feature_dir, service, splits, params, mode="history", tuned=None):
    frame, target, columns = load_common_rows(
        feature_dir, service, max(split.eval_end for split in splits)
    )
    base_key, combined_key = columns
    if mode in {"ablation", "tuned_dropoffs"}:
        columns.update(ablation_variants(service, columns[base_key], columns[combined_key]))
    for split in splits:
        full_train, evaluation = split_frames(frame, split)
        cutoff = pd.Timestamp(split.train_end)
        # A fixed training-only seasonal scale makes the MASE comparison
        # meaningful even when a model uses fewer training months.
        scales, _, _ = training_statistics(full_train, service)
        reference = pd.DataFrame({
            "actual_count": evaluation[f"{service}_pickups"],
            "actual_log": evaluation[target],
            "mase_scale": evaluation.zone.map(scales),
        })
        full_months = cutoff.month - 1
        variants = [("own_full", base_key, full_months), ("both_full", combined_key, full_months)]
        if mode == "ablation":
            variants.extend((key, key, full_months) for key in columns if key not in {base_key, combined_key})
        elif mode == "history":
            variants.extend((f"own_recent_{months}m", base_key, months) for months in RECENT_MONTHS)
        elif mode == "tuned_dropoffs":
            variants.extend((key, key, full_months) for key in ("add_dropoffs", "drop_dropoffs"))
        preparations = (
            (variant, key, months, full_train.loc[full_train.hour >= cutoff - pd.DateOffset(months=months)], {})
            for variant, key, months in variants
        )
        if mode == "sample_size":
            preparations = sample_variants(full_train, base_key, full_months)
        elif mode == "matched_history":
            preparations = matched_history_variants(full_train, base_key, cutoff, full_months)
        fold_params = params
        model_name = MODEL
        if tuned is not None:
            selected, rounds = tuned
            model_name = selected["model"]
            fold_params = {**params, **selected["params"], "n_estimators": rounds[split.name]}
        for variant, feature_key, months, train, metadata in preparations:
            start = cutoff - pd.DateOffset(months=months)
            if train.hour.dt.to_period("M").nunique() != months:
                raise ValueError(f"Missing training month for {service} {split.name} {variant}.")
            result = fit_and_score(train, evaluation, columns[feature_key], target, reference, fold_params)
            seed_label = f" seed={metadata['sample_seed']}" if metadata.get("sample_seed") is not None else ""
            print(f"{service} {split.name} {variant}{seed_label}: MAE={result['mae']:.4f}", flush=True)
            yield {
                "service": service, "split": split.name, "variant": variant,
                "feature_set": feature_key, "model": model_name, "train_months": months,
                "boosting_rounds": fold_params["n_estimators"],
                "n_features": len(columns[feature_key]), "train_rows": len(train),
                "train_start": start, "train_end_exclusive": cutoff,
                "validation_start": split.eval_start, "validation_end_exclusive": split.eval_end,
                **metadata, **result,
            }


def summarize(metrics, references=("own_full",)):
    keys = ["service", "split"]
    paired = metrics
    averages = ["n_features", "train_rows", "train_months", *METRICS, "encoding_seconds", "predict_seconds"]
    for variant in references:
        reference = metrics.loc[metrics.variant.eq(variant), keys + METRICS]
        paired = paired.merge(reference, on=keys, suffixes=("", f"_{variant}"), validate="many_to_one")
        for metric in METRICS:
            delta = f"delta_{metric}_vs_{variant}"
            paired[delta] = paired[metric] - paired.pop(f"{metric}_{variant}")
            averages.append(delta)
    fold_means = paired.groupby(["service", "variant", "split"], sort=False, as_index=False)[averages].mean()
    summary = fold_means.groupby(["service", "variant"], sort=False).agg(
        folds=("split", "size"),
        **{f"mean_{column}": (column, "mean") for column in averages},
    )
    return paired, summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=Path("features_v2"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--service", choices=SERVICES, action="append")
    parser.add_argument("--split", choices=SPLITS, action="append")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--ablation", dest="mode", action="store_const", const="ablation",
                       help="Add each cross-service feature group alone, then remove each from the full set.")
    modes.add_argument("--sample-size", dest="mode", action="store_const", const="sample_size",
                       help="Vary the number of fitting rows within a fixed training-history window.")
    modes.add_argument("--matched-history", dest="mode", action="store_const", const="matched_history",
                       help="Compare recent and broad historical windows at an equal fitting-row count.")
    modes.add_argument("--tuned-dropoffs", dest="mode", action="store_const", const="tuned_dropoffs",
                       help="Check Yellow Taxi dropoff variants with the team's frozen tuned XGBoost.")
    parser.set_defaults(mode="history")
    args = parser.parse_args()
    required = ("features.parquet", "feature_sets.json", "feature_manifest.json")
    missing = [name for name in required if not (args.feature_dir / name).is_file()]
    if missing:
        parser.error(f"Missing matching feature exports in {args.feature_dir}: {', '.join(missing)}")
    default_services = ("yellow",) if args.mode == "tuned_dropoffs" else SERVICES
    services = list(dict.fromkeys(args.service or default_services))
    if args.mode == "tuned_dropoffs" and services != ["yellow"]:
        parser.error("--tuned-dropoffs supports Yellow Taxi, the target of the original finding.")
    splits = [SPLITS[name] for name in dict.fromkeys(args.split or SPLITS)]
    params = BASELINE_PARAMS[MODEL]
    tuned = tuned_yellow_parameters() if args.mode == "tuned_dropoffs" else None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    service_results = []
    for service in services:
        rows = list(run_service(args.feature_dir, service, splits, params, mode=args.mode, tuned=tuned))
        service_metrics = pd.DataFrame(rows)
        service_metrics.to_csv(args.output_dir / f"{service}_runs.csv", index=False)
        service_results.append(service_metrics)
    metrics = pd.concat(service_results, ignore_index=True)
    references = {
        "ablation": ("own_full", "both_full"),
        "tuned_dropoffs": ("own_full", "both_full"),
        "matched_history": ("recent_3m",),
    }
    paired, summary = summarize(metrics, references.get(args.mode, ("own_full",)))
    paired.to_csv(args.output_dir / "fold_comparisons.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    config = {
        "model": MODEL, "parameters": params, "services": services,
        "validation_folds": [split.name for split in splits],
        "feature_dir": args.feature_dir.as_posix(),
        "experiment": args.mode,
    }
    if args.mode in {"ablation", "tuned_dropoffs"}:
        config["cross_service_feature_groups"] = CROSS_SERVICE_GROUPS
    if args.mode == "history":
        config["recent_training_months"] = RECENT_MONTHS
    if args.mode == "sample_size":
        config["sample_percentages"] = (*SAMPLE_PERCENTAGES, 100)
        config["sample_seeds"] = SAMPLE_SEEDS
        config["sampling_strata"] = ["month", "hour_of_day"]
    if args.mode == "matched_history":
        config["recent_training_months"] = MATCHED_RECENT_MONTHS
        config["sample_seeds"] = SAMPLE_SEEDS
        config["sampling_strata"] = ["hour_of_day", "month"]
        config["sampling_rule"] = "Match recent counts per hour of day; allocate proportionally to all eligible months."
    if tuned is not None:
        selected, rounds = tuned
        config["tuned_model"] = selected["model"]
        config["parameters"] = {**params, **selected["params"]}
        del config["parameters"]["n_estimators"]
        config["boosting_rounds_by_fold"] = {split.name: rounds[split.name] for split in splits}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
