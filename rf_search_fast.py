"""Faster Random Forest tuning (round 4). Never evaluates 2024.

What changed versus rf_search.py (left untouched, its runs stay valid):
  1. Trees get integer-coded categoricals as one dense float32 matrix (29 columns)
     instead of ~325 sparse one-hot columns. Trees do not need one-hot encoding.
  2. Each tree is grown on a row subsample (max_samples), using all CPU cores.
  3. Hyperparameters are searched on FHVHV (main target) on the July fold; the
     chosen settings are then validated on all five folds and applied to Yellow.
  4. The n_estimators curve comes from ONE large forest (running average of its
     trees), instead of refitting forests of different sizes.
  5. Every fit appends one short line to RF_TUNING_LOG.md.

Stages:  bench -> screen -> final -> trees
  bench   FHVHV, July, 50 trees: one-hot result (old) vs integer coding, with and
          without row subsampling. Shows where the speed-up comes from.
  screen  FHVHV, July, 50 trees: random sample of depth / leaf / feature-fraction.
  final   Top-k screen configs on FHVHV and the best one on Yellow: five folds,
          100 trees, saves predictions for the evaluation team.
  trees   Best final FHVHV config, July, 300 trees: error vs number of trees.

Scores are validation (tuning) scores, not test estimates.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

from baseline_models import (VALIDATION_SPLITS, load_inputs, score, split_frames,
                             training_statistics)

PROJECT = Path(__file__).resolve().parent
LOG_MD = PROJECT / "RF_TUNING_LOG.md"
SERVICES = ("fhvhv", "yellow")
SEED = 42

GRID = dict(max_depth=(16, 20, None), min_samples_leaf=(5, 10, 20, 50),
            max_features=(0.33, 0.5, 0.7))
ANCHOR = dict(max_depth=16, min_samples_leaf=10, max_features=0.5)   # best config of rounds 1-2
TREE_CHECKPOINTS = (10, 25, 50, 75, 100, 150, 200, 250, 300)


# ---------------------------------------------------------------- utilities
def log_md(text):
    """Append to the shared Markdown log (short lines only)."""
    with LOG_MD.open("a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)


def save_csv(path, frame):
    path = Path(path)
    tmp = path.with_suffix(".tmp.csv")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def trial_id(p):
    ms = "all" if p["max_samples"] is None else f"{p['max_samples']:g}"
    return (f"d{p['max_depth']}_leaf{p['min_samples_leaf']}_f{p['max_features']:g}"
            f"_s{ms}_n{p['n_estimators']}")


def fmt_minutes(seconds):
    return f"{seconds / 60:.1f}"


# ---------------------------------------------------------------- data
def _as_numeric(series):
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
    if series.dtype == bool:
        return series.astype(np.float32)
    return pd.to_numeric(series, errors="coerce")


def encode_fold(train, evaluation, columns):
    """Dense float32 matrices. Numeric-looking columns (zone, hour_of_day,
    day_of_week, flags, weather, lags) are used as numbers; text columns
    (borough) get integer codes learned on the training fold only (unseen -> -1)."""
    x_train = np.empty((len(train), len(columns)), dtype=np.float32, order="F")
    x_eval = np.empty((len(evaluation), len(columns)), dtype=np.float32, order="F")
    encodings = {}
    for j, col in enumerate(columns):
        tr, ev = _as_numeric(train[col]), _as_numeric(evaluation[col])
        if tr.notna().all() and ev.notna().all():
            x_train[:, j] = tr.to_numpy(dtype=np.float32)
            x_eval[:, j] = ev.to_numpy(dtype=np.float32)
        else:
            levels = sorted(pd.unique(train[col].astype(str)))
            codes = {v: i for i, v in enumerate(levels)}
            encodings[col] = levels
            x_train[:, j] = train[col].astype(str).map(codes).to_numpy(dtype=np.float32)
            x_eval[:, j] = evaluation[col].astype(str).map(codes).fillna(-1).to_numpy(dtype=np.float32)
    return x_train, x_eval, encodings


def prediction_frame(train, evaluation, service, target, logs):
    logs = np.maximum(np.asarray(logs, dtype=float), 0)
    if not np.isfinite(logs).all():
        raise ValueError("Nonfinite predictions.")
    scales, levels, threshold = training_statistics(train, service)
    pred = evaluation[["zone", "borough", "hour", "hour_of_day"]].copy()
    pred["actual_count"] = evaluation[f"{service}_pickups"].to_numpy()
    pred["actual_log"] = evaluation[target].to_numpy()
    pred["pred_log"], pred["pred_count"] = logs, np.expm1(logs)
    pred["mase_scale"] = pred.zone.map(scales)
    pred["demand_level"] = pred.zone.map(levels).fillna("unseen_zone")
    pred["busy"] = pred.actual_count > threshold
    return pred, threshold


class FoldCache:
    """Loads a service once and encodes each split once."""

    def __init__(self, feature_dir):
        self.feature_dir, self.service, self.frame = Path(feature_dir), None, None
        self.split_name, self.data = None, None

    def get(self, service, split):
        if service != self.service:
            end = max(s.eval_end for s in VALIDATION_SPLITS)   # 2023-12-01: 2024 never loaded
            self.frame, self.columns, self.target, self.key, _ = load_inputs(
                self.feature_dir, service, end_exclusive=end)
            self.service, self.split_name = service, None
        if split.name != self.split_name:
            train, evaluation = split_frames(self.frame, split)
            x_train, x_eval, enc = encode_fold(train, evaluation, self.columns)
            self.data = (train, evaluation, x_train, x_eval, enc)
            self.split_name = split.name
        return self.data


# ---------------------------------------------------------------- one fit
def run_fit(cache, root, stage, service, split, params, n_jobs, save_predictions=False,
            curve=None):
    dest = root / stage / service / trial_id(params) / split.name
    done = dest / "done.json"
    if done.exists():
        return json.loads(done.read_text())["metrics"]
    dest.mkdir(parents=True, exist_ok=True)
    train, evaluation, x_train, x_eval, _ = cache.get(service, split)
    target, columns = cache.target, cache.columns
    label = f"{stage} | {service} | {trial_id(params)} | {split.name}"
    print(f"START {label}; train={len(train):,} rows x {x_train.shape[1]} cols", flush=True)

    forest = RandomForestRegressor(**params, bootstrap=True, n_jobs=n_jobs, random_state=SEED)
    t0 = time.perf_counter()
    forest.fit(x_train, train[target].to_numpy())
    fit_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    logs = forest.predict(x_eval)
    predict_seconds = time.perf_counter() - t0
    pred, threshold = prediction_frame(train, evaluation, service, target, logs)
    try:   # sklearn Tree: 64-byte node struct + 8-byte value per node
        model_mb = sum(t.tree_.node_count for t in forest.estimators_) * 72 / 1e6
    except AttributeError:
        model_mb = float("nan")
    metrics = dict(service=service, stage=stage, split=split.name, trial=trial_id(params),
                   encoding="integer_dense", **params, train_rows=len(train), model_mb=model_mb,
                   n_features=x_train.shape[1], busy_threshold=threshold, **score(pred),
                   fit_seconds=fit_seconds, predict_seconds=predict_seconds, n_jobs=n_jobs)

    importance = pd.DataFrame({"feature": columns, "importance": forest.feature_importances_})
    save_csv(dest / "feature_importance.csv", importance.sort_values("importance", ascending=False))
    if save_predictions:
        tmp = dest / "predictions.tmp.parquet"
        pred.to_parquet(tmp, index=False)
        tmp.replace(dest / "predictions.parquet")
    if curve is not None:   # error vs number of trees, from running averages of this forest
        rows, total, k = [], np.zeros(len(x_eval)), 0
        for tree in forest.estimators_:
            total += tree.predict(x_eval)
            k += 1
            if k in curve:
                p, _ = prediction_frame(train, evaluation, service, target, total / k)
                rows.append(dict(n_trees=k, **score(p)))
        curve_frame = pd.DataFrame(rows)
        save_csv(dest / "tree_curve.csv", curve_frame)
        metrics["tree_curve"] = curve_frame[["n_trees", "mae"]].to_dict("records")

    save_csv(dest / "metrics.csv", pd.DataFrame([{k: v for k, v in metrics.items() if k != "tree_curve"}]))
    save_json(done, {"metrics": metrics})
    log_md(f"- {service} · {split.name} · `{trial_id(params)}` · MAE {metrics['mae']:.4f} · "
           f"RMSE {metrics['rmse']:.3f} · MASE {metrics['mase']:.4f} · 拟合 {fmt_minutes(fit_seconds)} 分钟"
           + (f" · 模型约 {model_mb:,.0f} MB" if model_mb == model_mb else ""))
    print(f"DONE {label}; MAE={metrics['mae']:.4f}; fit {fmt_minutes(fit_seconds)} min", flush=True)
    del forest
    return metrics


def summarize(metrics):
    frame = pd.DataFrame([{k: v for k, v in m.items() if k != "tree_curve"} for m in metrics])
    keys = ["service", "trial", "n_estimators", "max_depth", "min_samples_leaf",
            "max_features", "max_samples"]
    frame["max_depth"] = frame["max_depth"].astype(object)
    frame["max_samples"] = frame["max_samples"].astype(object)
    return (frame.groupby(keys, dropna=False)
            .agg(folds=("split", "nunique"), mae=("mae", "mean"), rmse=("rmse", "mean"),
                 mase=("mase", "mean"), fit_minutes=("fit_seconds", lambda s: s.sum() / 60))
            .reset_index().sort_values(["service", "mae"]).reset_index(drop=True))


def params_of(row, n_estimators, max_samples):
    depth = row["max_depth"]
    depth = None if depth is None or (isinstance(depth, float) and np.isnan(depth)) or depth == "None" else int(depth)
    return dict(n_estimators=n_estimators, max_depth=depth,
                min_samples_leaf=int(row["min_samples_leaf"]),
                max_features=float(row["max_features"]), max_samples=max_samples)


# ---------------------------------------------------------------- stages
def stage_plan(root, stage, max_samples, screen_n, top_k, services, grid=None, final_trees=100,
               tune_service="fhvhv"):
    july = VALIDATION_SPLITS[0]
    if stage == "bench":
        base = dict(n_estimators=50, **ANCHOR)
        return [("fhvhv", july, {**base, "max_samples": None}, {}),
                ("fhvhv", july, {**base, "max_samples": max_samples}, {})]
    if stage == "screen":
        grid = grid or GRID
        combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
        if screen_n >= len(combos):          # small grid: try every combination
            chosen = combos
        else:                                # large grid: random sample, anchor always included
            anchor = [ANCHOR] if ANCHOR in combos else []
            others = [c for c in combos if c not in anchor]
            chosen = anchor + random.Random(SEED).sample(others, screen_n - len(anchor))
        return [(tune_service, july, dict(n_estimators=50, **c, max_samples=max_samples), {})
                for c in chosen]
    if stage == "final":
        screen = pd.read_csv(root / "screen" / "summary.csv")
        screen = screen[screen.service == tune_service].sort_values("mae").head(top_k)
        if screen.empty:
            raise FileNotFoundError("Run the screen stage first.")
        configs = [params_of(r, final_trees, max_samples) for _, r in screen.iterrows()]
        plan = [(tune_service, s, c, {"save_predictions": True}) for c in configs for s in VALIDATION_SPLITS]
        if tune_service == "fhvhv" and "yellow" in services:   # Yellow borrows the FHVHV winner
            plan += [("yellow", s, configs[0], {"save_predictions": True}) for s in VALIDATION_SPLITS]
        return [p for p in plan if p[0] in services or p[0] == tune_service]
    if stage == "trees":
        final = pd.read_csv(root / "final" / "summary.csv")
        best = final[(final.service == "fhvhv") & (final.folds == len(VALIDATION_SPLITS))]
        if best.empty:
            raise FileNotFoundError("Run the final stage first.")
        config = params_of(best.sort_values("mae").iloc[0], max(TREE_CHECKPOINTS), max_samples)
        return [("fhvhv", july, config, {"curve": set(TREE_CHECKPOINTS)})]
    raise ValueError(f"Unknown stage {stage}")


STAGE_NOTE = {
    "bench": "FHVHV 7 月一折、50 棵树：整数编码（全量行 / 抽样行）对比旧的 one-hot 结果",
    "screen": "FHVHV 7 月一折、50 棵树：随机抽取深度 / 叶节点 / 特征比例组合",
    "final": "前几名配置在 FHVHV 五折验证（100 棵树），最佳配置直接用于 Yellow 五折",
    "trees": "最佳配置一次训练 300 棵树，用前 k 棵树的平均画误差曲线",
}


def run_stage(stage, feature_dir="features_v2", output_dir="results/rf_tuning_fast",
              n_jobs=-1, max_samples=0.25, screen_n=12, top_k=2, services=SERVICES,
              grid=None, final_trees=100, note=None, tune_service="fhvhv"):
    root = Path(output_dir)
    (root / stage).mkdir(parents=True, exist_ok=True)
    lock = root / ".running.lock"
    with lock.open("x") as f:   # refuses to start if another run is active
        f.write(f"PID {os.getpid()} stage {stage}\n")
    try:
        plan = stage_plan(root, stage, max_samples, screen_n, top_k, list(services), grid, final_trees,
                          tune_service)
        save_json(root / stage / "run_config.json", dict(
            stage=stage, plan=[(s, sp.name, p) for s, sp, p, _ in plan], n_jobs=n_jobs,
            max_samples=max_samples, grid=grid, final_trees=final_trees, tune_service=tune_service,
            cpu_count=os.cpu_count(), seed=SEED, sklearn=sklearn.__version__,
            python=platform.python_version(), include_final_test=False))
        pending = sum(not (root / stage / s / trial_id(p) / sp.name / "done.json").exists()
                      for s, sp, p, _ in plan)
        if pending:   # nothing is logged when a finished stage is simply re-run
            stamp = datetime.now().strftime("%m-%d %H:%M")
            log_md(f"\n**{stamp} · {stage} 开始**（{note or STAGE_NOTE[stage]}；待拟合 {pending}/{len(plan)} 次，"
                   f"max_samples={max_samples}，n_jobs={n_jobs}，CPU {os.cpu_count()} 核）")
        cache, metrics, t0 = FoldCache(feature_dir), [], time.perf_counter()
        # Group by service, then split, so data is loaded/encoded once per fold.
        order = sorted(range(len(plan)), key=lambda i: (SERVICES.index(plan[i][0]),
                                                         plan[i][1].name, i))
        for i in order:
            service, split, params, extra = plan[i]
            metrics.append(run_fit(cache, root, stage, service, split, params, n_jobs, **extra))
        summary = summarize(metrics)
        save_csv(root / stage / "summary.csv", summary)
        save_csv(root / stage / "metrics.csv",
                 pd.DataFrame([{k: v for k, v in m.items() if k != "tree_curve"} for m in metrics]))
        if pending:
            _stage_footer(root, stage, summary, metrics, time.perf_counter() - t0)
        return summary
    finally:
        lock.unlink(missing_ok=True)


def _stage_footer(root, stage, summary, metrics, seconds):
    lines = [f"**{stage} 小结**（本次运行 {fmt_minutes(seconds)} 分钟）："]
    if stage == "bench":
        old = PROJECT / "results/rf_tuning_efficient/refine/summary.csv"
        if old.exists():
            o = pd.read_csv(old)
            o = o[(o.service == "fhvhv") & (o.trial == "d16_leaf10_f0.5_n50")]
            if not o.empty:
                lines.append(f"旧 one-hot：MAE {o.mae.iloc[0]:.4f}，拟合 {fmt_minutes(o.fit_seconds.iloc[0])} 分钟（4 核）。")
        for _, r in summary.iterrows():
            lines.append(f"整数编码 `{r.trial}`：MAE {r.mae:.4f}，拟合 {r.fit_minutes:.1f} 分钟。")
        lines.append("注意：特征比例 0.5 在两种编码下含义不同（旧：约 325 列取一半；新：29 列取一半）。")
    elif stage == "trees":
        curve = metrics[0].get("tree_curve", [])
        lines.append("树数 → MAE：" + "，".join(f"{c['n_trees']}: {c['mae']:.4f}" for c in curve))
    else:
        top = summary[summary.folds == summary.folds.max()]
        for service in top.service.unique():
            best = top[top.service == service].iloc[0]
            borrowed = stage == "final" and service == "yellow" and "fhvhv" in set(top.service)
            name = "yellow（沿用 fhvhv 最佳配置）" if borrowed else f"{service} 最佳"
            lines.append(f"{name} `{best.trial}`：MAE {best.mae:.4f}，RMSE {best.rmse:.3f}，"
                         f"MASE {best.mase:.4f}（{int(best.folds)} 折平均）。")
    lines.append(f"详细结果：`{root / stage / 'summary.csv'}`")
    log_md("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("bench", "screen", "final", "trees"), required=True)
    ap.add_argument("--feature-dir", default="features_v2")
    ap.add_argument("--output-dir", default="results/rf_tuning_fast")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--max-samples", type=float, default=0.25)
    ap.add_argument("--screen-n", type=int, default=12)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--services", nargs="+", choices=SERVICES, default=list(SERVICES))
    a = ap.parse_args()
    print(run_stage(a.stage, a.feature_dir, a.output_dir, a.n_jobs, a.max_samples,
                    a.screen_n, a.top_k, a.services).to_string(index=False))
