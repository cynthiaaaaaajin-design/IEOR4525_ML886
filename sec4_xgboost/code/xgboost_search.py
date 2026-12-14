"""Run a resumable CPU-only XGBoost search on the Section 2 validation folds."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import signal
import statistics
import subprocess
import sys
import time

SERVICES = ("yellow", "fhvhv")
METRICS = ("mae", "rmse", "mase")
FOLDS = tuple(f"val_2023_{month:02}" for month in range(7, 12))
INPUTS = ("features.parquet", "feature_sets.json", "feature_manifest.json")
THREADS = (4, 6, 8)
MEMORY_MIB = 5 * 1024
REG_ALPHA = (0.0, 0.01, 0.1, 0.5, 2.0)
BASE = dict(max_depth=6, learning_rate=0.10, min_child_weight=1.0,
            subsample=1.0, colsample_bytree=1.0, reg_alpha=0.0, reg_lambda=1.0)
PROBES = [BASE, dict(BASE, max_depth=4), dict(BASE, max_depth=8),
          dict(BASE, learning_rate=0.05), dict(BASE, min_child_weight=8.0),
          dict(BASE, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0)]
ROUNDS = 500
PATIENCE = 25


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def write(path, value, json_value=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        if json_value:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
        else:
            handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def measure_rss():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if platform.system() == "Darwin" else 1024)


def worker(args):
    import numpy as np
    import pandas as pd
    from xgboost import XGBRegressor
    from baseline_models import load_inputs, score, split_frames, training_statistics
    from tree_models import BASELINE_PARAMS, SPLITS, encode

    root = args.folder
    job = read(root / "job.json")
    service = job["service"]
    threads = job["threads"]
    reference = pd.read_csv(Path(__file__).resolve().parent / "sections_3_4_results/untuned/metrics.csv")
    reference = reference[(reference.service == service) & (reference.model == "xgboost")].set_index("split")
    frame, columns, target, key, _ = load_inputs(
        args.features, service, end_exclusive=SPLITS[FOLDS[-1]].eval_end)
    if len(columns) != 29 or not {"month_sin", "month_cos"}.issubset(columns):
        raise ValueError("Unexpected v4 predictor list.")
    params = {**BASELINE_PARAMS["xgboost"], **job["params"],
              "n_estimators": ROUNDS, "n_jobs": threads}

    for split_name in job["folds"]:
        out = root / split_name
        if (out / "metrics.json").is_file():
            continue
        overall = time.perf_counter()
        split = SPLITS[split_name]
        train, evaluate = split_frames(frame, split)
        expected = reference.loc[split_name]
        if len(train) != expected.train_rows or len(evaluate) != expected.n:
            raise ValueError(f"Retained row counts differ from the baseline for {split_name}.")
        cutoff = pd.Timestamp(split.train_end) - pd.Timedelta(days=14)
        inner = train.loc[train.hour < cutoff]
        tail = train.loc[train.hour >= cutoff]
        if inner.empty or tail.hour.nunique() < 24:
            raise ValueError(f"Insufficient chronological early-stopping data for {split_name}.")
        inner_x, tail_x = encode(inner, tail, columns, "xgboost")
        start = time.perf_counter()
        search_model = XGBRegressor(**params, early_stopping_rounds=PATIENCE, eval_metric="rmse")
        search_model.fit(inner_x, inner[target], eval_set=[(tail_x, tail[target])], verbose=False)
        stop_seconds = time.perf_counter() - start
        best_rounds = search_model.best_iteration + 1
        fitted_rounds = search_model.get_booster().num_boosted_rounds()
        tail_rows = len(tail)
        tail_hours = tail.hour.nunique()
        del search_model, inner, tail, inner_x, tail_x
        train_x, eval_x = encode(train, evaluate, columns, "xgboost")
        start = time.perf_counter()
        model = XGBRegressor(**dict(params, n_estimators=best_rounds))
        model.fit(train_x, train[target])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        with np.errstate(over="raise", invalid="raise"):
            log_predictions = np.maximum(model.predict(eval_x).astype(np.float64), 0)
            predictions = np.expm1(log_predictions)
        predict_seconds = time.perf_counter() - start
        if not np.isfinite(predictions).all():
            raise ValueError(f"Nonfinite predictions in {split_name}.")
        actual_count = f"{service}_pickups"
        pred = evaluate[["zone", "borough", "hour", "hour_of_day"]].copy()
        pred["actual_count"] = evaluate[actual_count].to_numpy()
        pred["actual_log"] = evaluate[target].to_numpy()
        pred["pred_count"], pred["pred_log"] = predictions, log_predictions
        scales, levels, busy = training_statistics(train, service)
        pred["mase_scale"] = pred.zone.map(scales)
        pred["demand_level"] = pred.zone.map(levels).fillna("unseen_zone")
        pred["busy"] = pred.actual_count > busy
        scores = score(pred)
        if not all(np.isfinite(scores[name]) for name in METRICS):
            raise ValueError(f"Nonfinite validation metric in {split_name}.")
        if "benchmark" not in job:
            out.mkdir(parents=True, exist_ok=True)
            model.save_model(out / ".model.tmp.ubj")
            (out / ".model.tmp.ubj").replace(out / "model.ubj")
            pred.to_parquet(out / ".predictions.tmp.parquet", index=False)
            (out / ".predictions.tmp.parquet").replace(out / "xgboost_predictions.parquet")
        metadata = {
            "service": service, "feature_set": key, "split": split_name,
            "train_rows": len(train), "train_first_hour": str(train.hour.min()),
            "train_last_hour": str(train.hour.max()), "eval_first_hour": str(evaluate.hour.min()),
            "eval_last_hour": str(evaluate.hour.max()), **scores,
            "threads": threads, "best_rounds": best_rounds, "early_stop_fitted_rounds": fitted_rounds,
            "early_stop_tail_rows": tail_rows, "early_stop_tail_hours": tail_hours,
            "early_stop_seconds": stop_seconds, "fit_seconds": fit_seconds,
            "prediction_seconds": predict_seconds, "wall_seconds": time.perf_counter() - overall,
            "peak_mib": measure_rss(),
            "gain_importance": model.get_booster().get_score(importance_type="gain"),
            "categories": {c: train_x[c].cat.categories.tolist()
                           for c in train_x.select_dtypes(include="category").columns},
            "predictors": columns, "params": dict(params, n_estimators=best_rounds),
        }
        write(out / "metrics.json", metadata)
        print(f"{timestamp()} {service} {split_name} {threads} threads "
              f"MAE={scores['mae']:.5f} rounds={best_rounds} "
              f"fit+stop={fit_seconds+stop_seconds:.2f}s", flush=True)
        del model, pred, train_x, eval_x, train, evaluate


def execute(args, folder, deadline):
    elapsed = time.monotonic()
    log_path = folder / "worker.log"
    job = read(folder / "job.json")
    env = dict(os.environ, PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               OMP_NUM_THREADS=str(job["threads"]))
    with log_path.open("a") as log:
        child = subprocess.Popen(
            [sys.executable, __file__, "worker", "--features", str(args.features),
             "--folder", str(folder)], start_new_session=True, env=env,
            stdout=log, stderr=subprocess.STDOUT)
        guard = subprocess.Popen([sys.executable, __file__, "guard", str(os.getpid()),
                                  str(child.pid), str(deadline)], start_new_session=True)
        try:
            while child.poll() is None:
                if time.time() >= deadline - 2:
                    return {"state": "interrupted", "reason": "Search time budget expired."}
                ps = subprocess.run(["ps", "-o", "rss=", "-p", str(child.pid)],
                                    capture_output=True, text=True)
                rss = ps.stdout.strip()
                if rss and int(rss) > MEMORY_MIB * 1024:
                    return {"state": "failed", "reason": "Worker exceeded the 5 GiB RSS limit."}
                time.sleep(0.6)
            if child.returncode:
                return {"state": "failed", "reason": f"Worker exit code {child.returncode}",
                        "log": str(log_path)}
        finally:
            if child.poll() is None:
                kill_group(child.pid)
                child.wait()
            guard.terminate()
            guard.wait()
    return {"state": "complete", "seconds": time.monotonic() - elapsed}


def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def guard(owner, group, deadline):
    while time.time() < deadline:
        try:
            os.kill(owner, 0)
        except ProcessLookupError:
            break
        time.sleep(0.8)
    kill_group(group)


def suggest(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.25, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 32.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 1.0),
        "reg_alpha": trial.suggest_categorical("reg_alpha", REG_ALPHA),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.20, 15.0, log=True),
    }


def folder_scores(folder, fold_names):
    return [read(folder / fold / "metrics.json") for fold in fold_names
            if (folder / fold / "metrics.json").is_file()]


def csv_report(path, rows):
    if not rows:
        return
    import io
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write(path, buf.getvalue(), json_value=False)


def updates(root, state, active=None):
    config = read(root / "run_config.json")
    benches = [row for path in sorted((root / "benchmark").glob("*/result.json"))
               if (row := read(path))]
    labels = [read(path) for path in sorted((root / "trials").glob("*/*/result.json"))]
    folds = []
    for job_path in sorted((root / "trials").glob("*/*/job.json")):
        job = read(job_path)
        for row in folder_scores(job_path.parent, job["folds"]):
            columns = ("service", "feature_set", "split", "train_rows", "n", *METRICS,
                       "mase_coverage", "threads", "best_rounds", "early_stop_fitted_rounds",
                       "early_stop_tail_rows", "early_stop_tail_hours", "early_stop_seconds",
                       "fit_seconds", "prediction_seconds", "wall_seconds", "peak_mib")
            folds.append({"trial": job["trial"], **{k: row[k] for k in columns}})
    ranked = [row for row in labels if row["state"] == "complete"]
    csv_report(root / "benchmarks.csv", benches)
    csv_report(root / "fold_metrics.csv", folds)
    csv_report(root / "trials.csv", ranked)
    front = {}
    status = {"state": state, "active": active, "updated": timestamp(),
              "completed_trials": {s: sum(row["service"] == s for row in ranked) for s in SERVICES},
              "completed_folds": len(folds),
              "failed_trials": [row for row in labels if row["state"] != "complete"]}
    lines = ["# XGBoost tuning", "", f"- Updated {status['updated']}", f"- Status {state}",
             f"- Active {active or '—'}", f"- Completed folds {len(folds)}",
             f"- Worker threads {config.get('threads', 'benchmarking')}", ""]
    if benches:
        lines += ["| Threads | Fold wall time (s) | Fit + early stopping (s) | Peak RSS (MiB) |",
                  "|---:|---:|---:|---:|"]
        for row in benches:
            lines.append(f"| {row['threads']} | {row['wall_seconds']:.2f} | "
                         f"{row['fit_and_stop_seconds']:.2f} | {row['peak_mib']:.0f} |")
        lines.append("")
    lines += ["| Service | Complete trials | Best MAE | Best RMSE | Best MASE |",
              "|---|---:|---:|---:|---:|"]
    for service in SERVICES:
        local = [r for r in ranked if r["service"] == service]
        front[service] = [
            r["trial"] for r in local if not any(
                all(peer[m] <= r[m] for m in METRICS) and any(peer[m] < r[m] for m in METRICS)
                for peer in local)]
        minima = [f"{min(r[m] for r in local):.5f}" if local else "—" for m in METRICS]
        lines.append(f"| {service} | {len(local)} | {' | '.join(minima)} |")
    status["pareto_trials"] = front
    write(root / "status.json", status)
    write(root / "progress.md", "\n".join(lines) + "\n", json_value=False)


def conduct(args):
    import optuna
    from optuna.trial import TrialState

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    root = args.folder
    config_path = root / "run_config.json"
    config = read(config_path)
    inputs = {name: digest(args.features / name) for name in INPUTS}
    frozen = read(Path(__file__).resolve().parent / "sections_3_4_results/untuned/run_config.json")
    reference = {name: data["sha256"] for name, data in
                 frozen["service_input_policies"]["yellow"]["source_files"].items()}
    if inputs != reference:
        raise ValueError("Features differ from the published baseline input hashes.")
    if config is None:
        config = {"started": timestamp(), "deadline_epoch": time.time() + args.minutes * 60,
                  "feature_hashes": inputs, "code_sha256": digest(Path(__file__)),
                  "trial_target_per_service": args.trials, "splits": list(FOLDS), "seed": 42,
                  "round_cap": ROUNDS, "early_stopping_patience": PATIENCE,
                  "early_stopping_period": "last 14 calendar days of fold training",
                  "objectives": list(METRICS), "baseline_commit": "79c8047",
                  "baseline_comparison": "equal-weight mean over all five validation folds",
                  "xgboost_version": "2.1.4", "rf_trials": 0, "include_final_test": False}
        write(config_path, config)
    elif config["feature_hashes"] != inputs or config["code_sha256"] != digest(Path(__file__)):
        raise ValueError("Search inputs or program changed since this run was started.")
    deadline = config["deadline_epoch"]

    if "threads" not in config:
        measurements = []
        for threads in THREADS:
            folder = root / "benchmark" / str(threads)
            result = read(folder / "result.json")
            if result is None:
                write(folder / "job.json", {"service": "fhvhv", "threads": threads, "params": BASE,
                                            "folds": [FOLDS[-1]], "benchmark": True})
                updates(root, "benchmarking", f"FHVHV November, {threads} threads")
                outcome = execute(args, folder, deadline)
                if outcome["state"] != "complete":
                    print(f"{threads}-thread benchmark: {outcome}", flush=True)
                    continue
                row = folder_scores(folder, [FOLDS[-1]])[0]
                result = {k: row[k] for k in ("threads", "wall_seconds", "peak_mib", "mae", "best_rounds")}
                result["fit_and_stop_seconds"] = row["fit_seconds"] + row["early_stop_seconds"]
                write(folder / "result.json", result)
            measurements.append(result)
        if not measurements:
            raise RuntimeError("No thread benchmark succeeded.")
        fastest = min(row["wall_seconds"] for row in measurements)
        config["threads"] = min(row["threads"] for row in measurements
                                if row["wall_seconds"] <= fastest * 1.05)
        write(config_path, config)

    studies = {
        s: optuna.create_study(study_name=f"xgboost-{s}", storage=f"sqlite:///{root / 'optuna.sqlite3'}",
                               directions=["minimize"] * 3, load_if_exists=True)
        for s in SERVICES
    }
    for service, study in studies.items():
        for trial in study.get_trials(states=(TrialState.RUNNING,)):
            folder = root / "trials" / service / f"{trial.number:03d}"
            if len(folder_scores(folder, FOLDS)) == len(FOLDS):
                finish_trial(service, trial.number, study, folder, {})
            elif (folder / "job.json").is_file() and time.time() < deadline - 20:
                updates(root, "resuming", f"{service} candidate {trial.number}")
                finish_trial(service, trial.number, study, folder, execute(args, folder, deadline))
            else:
                study.tell(trial.number, state=TrialState.FAIL, skip_if_finished=True)
        if not study.trials:
            for probe in PROBES:
                study.enqueue_trial(probe)

    while time.time() < deadline - 20:
        policy = read(root / "search_policy.json", {})
        targets = policy.get("targets", {})
        scheduled = False
        for offset, service in enumerate(SERVICES):
            study = studies[service]
            done = [t for t in study.trials if t.state.is_finished()]
            if len(done) >= targets.get(service, config["trial_target_per_service"]):
                continue
            if policy.get("stop_after_trial") or time.time() >= deadline - 20:
                updates(root, "stopped at trial boundary")
                return
            recent = [read(p)["trial_seconds"] for p in
                      (root / "trials" / service).glob("*/result.json")
                      if read(p)["state"] == "complete"]
            if recent and deadline-time.time() < max(30, statistics.median(recent[-4:]) * 1.15):
                updates(root, "time budget reached")
                return
            seed = 42 + offset*1000 + len(done)
            if len(done) < 12:
                study.sampler = optuna.samplers.RandomSampler(seed=seed)
            else:
                study.sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=6)
            trial = study.ask()
            params = suggest(trial)
            folder = root / "trials" / service / f"{trial.number:03d}"
            write(folder / "job.json", {"service": service, "trial": trial.number,
                                        "threads": config["threads"], "params": params,
                                        "folds": list(FOLDS)})
            updates(root, "searching", f"{service} candidate {trial.number}")
            outcome = execute(args, folder, deadline)
            finish_trial(service, trial.number, study, folder, outcome)
            updates(root, "searching")
            scheduled = True
        if not scheduled:
            updates(root, "complete")
            return
    updates(root, "time budget reached")


def finish_trial(service, number, study, folder, outcome):
    from optuna.trial import TrialState
    rows = folder_scores(folder, FOLDS)
    if len(rows) != len(FOLDS):
        reason = outcome.get("reason", "Incomplete folds")
        write(folder / "result.json", {"service": service, "trial": number,
                                        "state": outcome.get("state", "failed"), "reason": reason})
        study.tell(number, state=TrialState.FAIL, skip_if_finished=True)
        return
    scores = {metric: statistics.mean(row[metric] for row in rows) for metric in METRICS}
    total_fit = sum(row["fit_seconds"] + row["early_stop_seconds"] for row in rows)
    job = read(folder / "job.json")
    result = {"service": service, "trial": number, "state": "complete", **scores,
              "fit_and_stop_seconds": total_fit,
              "trial_seconds": outcome.get("seconds", sum(row["wall_seconds"] for row in rows)),
              "max_peak_mib": max(row["peak_mib"] for row in rows),
              "round_cap_folds": sum(row["early_stop_fitted_rounds"] == ROUNDS for row in rows),
              **job["params"]}
    write(folder / "result.json", result)
    study.tell(number, [scores[m] for m in METRICS], skip_if_finished=True)
    print(f"{timestamp()} {service} candidate {number} complete "
          f"MAE={scores['mae']:.5f} RMSE={scores['rmse']:.5f} MASE={scores['mase']:.5f} "
          f"trial={result['trial_seconds']:.1f}s", flush=True)


def main():
    if sys.argv[1:2] == ["guard"]:
        guard(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker"))
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--minutes", type=int, default=90)
    args = parser.parse_args()
    args.features = args.features.resolve()
    args.folder = args.folder.resolve()
    if args.mode == "worker":
        worker(args)
        return
    args.folder.mkdir(parents=True, exist_ok=True)
    with (args.folder / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            conduct(args)
        except BaseException:
            if (args.folder / "run_config.json").exists():
                updates(args.folder, "error or interruption")
            raise


if __name__ == "__main__":
    main()
