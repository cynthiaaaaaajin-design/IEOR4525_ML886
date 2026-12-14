"""PDF-alignment supplementary checks for Section 2 (review only, 2023 data only).

1. Cross-service predictors for HM/OLS (yellow_plus_fhvhv, fhvhv_plus_yellow).
2. OLS accuracy/time vs amount of training data (recent 1/3 months, 25%/50% row samples).
3. tracemalloc peak memory for HM / OLS fit and Lasso path on the November fold.
4. Zone-relative busy slice (actual > zone x hour-of-day training 95th pct).
Never loads rows at or after 2023-12-01.
"""
import json, sys, time, tracemalloc
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from baseline_models import (VALIDATION_SPLITS, HistoricalMean, linear_model, load_inputs,
                             split_frames, training_statistics, score, run_experiments)
from lasso_models import fit_lasso_path, transformed, predict_at

OUT = Path("results/claude_audit")
END = "2023-12-01"

def predict_frame(model, ev, columns, service, target, stats):
    logs = np.maximum(model.predict(ev[columns]), 0); counts = np.expm1(logs)
    scales, levels, thr = stats
    p = ev[["zone", "hour", "hour_of_day"]].copy()
    p["actual_count"] = ev[f"{service}_pickups"].to_numpy(); p["actual_log"] = ev[target].to_numpy()
    p["pred_count"], p["pred_log"] = counts, logs
    p["mase_scale"] = p.zone.map(scales)
    return p

# 1. cross-service via official runner (HM + OLS + naive), validation folds only
cross_dir = OUT / "a6_cross_service_baselines"
if not cross_dir.exists():
    run_experiments("features_v2", cross_dir, ("yellow", "fhvhv"), False,
                    feature_keys={"yellow": "yellow_plus_fhvhv", "fhvhv": "fhvhv_plus_yellow"})

rows, mem, busy = [], [], []
for service in ("yellow", "fhvhv"):
    frame, columns, target, key, _ = load_inputs("features_v2", service, end_exclusive=END)
    for split in VALIDATION_SPLITS:
        train, ev = split_frames(frame, split)
        stats = training_statistics(train, service)  # full-fold scales so metrics stay comparable
        months = train.hour.dt.to_period("M")
        variants = {"full": train}
        for k in (1, 3):
            keep = sorted(months.unique())[-k:]
            variants[f"recent_{k}m"] = train[months.isin(keep)]
        for frac in (0.25, 0.5):
            variants[f"sample_{int(frac*100)}"] = train.sample(frac=frac, random_state=0)
        for name, tr in variants.items():
            m = linear_model(columns); t0 = time.perf_counter(); m.fit(tr[columns], tr[target]); fit = time.perf_counter() - t0
            t0 = time.perf_counter(); p = predict_frame(m, ev, columns, service, target, stats); pt = time.perf_counter() - t0
            rows.append({"service": service, "split": split.name, "variant": name, "train_rows": len(tr),
                         "fit_seconds": fit, "predict_seconds": pt, **score(p)})
        # 4. zone-relative busy slice for HM and OLS (thresholds from training only)
        q = train.groupby(["zone", "hour_of_day"], observed=True)[f"{service}_pickups"].quantile(.95).rename("q95")
        evq = ev.join(q, on=["zone", "hour_of_day"])
        flag = (evq[f"{service}_pickups"] > evq["q95"]).to_numpy()
        for mname, mdl in (("historical_mean", HistoricalMean()), ("linear_regression", linear_model(columns))):
            mdl.fit(train[columns], train[target])
            p = predict_frame(mdl, ev, columns, service, target, stats)
            for g, part in ((True, p[flag]), (False, p[~flag])):
                busy.append({"service": service, "split": split.name, "model": mname,
                             "zone_relative_busy": g, **score(part)})
        if split.name == "val_2023_11":
            for mname, fn in (("historical_mean", lambda: HistoricalMean().fit(train[columns], train[target])),
                              ("linear_regression", lambda: linear_model(columns).fit(train[columns], train[target])),
                              ("lasso_13_alpha_path", lambda: fit_lasso_path(train, columns, target, np.logspace(-6, 0, 13)))):
                tracemalloc.start(); t0 = time.perf_counter(); fn(); s = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
                mem.append({"service": service, "model": mname, "train_rows": len(train),
                            "train_frame_mb": train.memory_usage(deep=True).sum() / 1e6,
                            "tracemalloc_peak_mb": peak / 1e6, "seconds": s})
        print(service, split.name, "done", flush=True)
    del frame

pd.DataFrame(rows).to_csv(OUT / "a6_ols_training_amount.csv", index=False)
pd.DataFrame(mem).to_csv(OUT / "a6_peak_memory.csv", index=False)
pd.DataFrame(busy).to_csv(OUT / "a6_zone_relative_busy.csv", index=False)
