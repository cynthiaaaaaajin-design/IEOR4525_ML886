"""Automatic follow-up RF tuning (round 8). Never evaluates 2024.

Starting point: the July (50-tree) winners of earlier rounds
  FHVHV  results/rf_tuning_round5/screen   (best: leaf 3, feature fraction 0.25)
  Yellow results/rf_tuning_yellow/screen   (best: leaf 5, feature fraction 0.25)
Both winners sit at the smallest feature fraction tried, so the only unexplored
direction is fewer features per split (smaller leaves are not tried: FHVHV
forests already reach ~4.5 GB). Each iteration tries smaller fractions on July;
if the best one beats the current July MAE by at least MIN_GAIN it is validated
on five folds and the search continues; otherwise it stops. Every decision is
written to RF_TUNING_LOG.md.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from rf_search_fast import PROJECT, log_md, run_stage

MIN_GAIN = 0.003          # stop when July MAE improves by less than 0.3 %
MAX_ITERS = 3
START = {"fhvhv": PROJECT / "results/rf_tuning_round5", "yellow": PROJECT / "results/rf_tuning_yellow"}
FRACTION_STEPS = [0.2, 0.15, 0.1, 0.05]   # 29 predictors -> 5, 4, 2, 1 features per split
NEXT_LEAF = {3: 5, 5: 10, 10: 20, 20: 50}


def july_best(folder, service):
    s = pd.read_csv(Path(folder) / "screen" / "summary.csv")
    s = s[s.service == service].sort_values("mae").iloc[0]
    return int(s.min_samples_leaf), float(s.max_features), float(s.mae)


def five_fold(folder, service):
    f = Path(folder) / "final" / "summary.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    s = s[(s.service == service) & (s.folds == 5)].sort_values("mae")
    return None if s.empty else float(s.mae.iloc[0])


def tune(service, out_root, n_jobs=-1):
    leaf, frac, mae = july_best(START[service], service)
    ref5 = five_fold(START[service], service)
    log_md(f"\n**自动调参 · {service}：** 起点 叶节点 {leaf}、特征比例 {frac:g}，7 月 MAE {mae:.4f}"
           + (f"，五折 MAE {ref5:.4f}" if ref5 else "") + f"；停止条件：7 月 MAE 提升 < {MIN_GAIN:.1%} 或 {MAX_ITERS} 次迭代。")
    for it in range(1, MAX_ITERS + 1):
        fracs = [f for f in FRACTION_STEPS if f < frac][:2]
        if not fracs:
            log_md(f"- {service} 第 {it} 次：没有更小的特征比例可试，停止。")
            break
        leaves = (leaf, NEXT_LEAF.get(leaf, leaf))
        folder = Path(out_root) / service / f"iter{it}"
        grid = dict(max_depth=(None,), min_samples_leaf=tuple(dict.fromkeys(leaves)), max_features=tuple(fracs))
        s = run_stage("screen", feature_dir=PROJECT / "features_v2", output_dir=folder, n_jobs=n_jobs, max_samples=None,
                      screen_n=99, grid=grid, tune_service=service, services=[service],
                      note=f"自动调参 {service} 第 {it} 次：叶节点 {leaves} × 特征比例 {fracs}")
        best = s.sort_values("mae").iloc[0]
        gain = (mae - best.mae) / mae
        if gain < MIN_GAIN:
            log_md(f"- {service} 第 {it} 次：最佳 `{best.trial}` 7 月 MAE {best.mae:.4f}，"
                   f"相对当前最佳 {mae:.4f} 提升 {gain:+.2%}，低于 {MIN_GAIN:.1%}，**停止**。")
            break
        log_md(f"- {service} 第 {it} 次：`{best.trial}` 7 月 MAE {best.mae:.4f}，提升 {gain:+.2%}，进入五折验证。")
        f = run_stage("final", feature_dir=PROJECT / "features_v2", output_dir=folder, n_jobs=n_jobs, max_samples=None, top_k=1, final_trees=100,
                      tune_service=service, services=[service],
                      note=f"自动调参 {service} 第 {it} 次：五折验证")
        new5 = float(f[f.service == service].mae.iloc[0])
        if ref5 is not None and new5 >= ref5 * (1 - MIN_GAIN):
            log_md(f"- {service} 第 {it} 次五折 MAE {new5:.4f}，相对之前五折 {ref5:.4f} 提升不足 {MIN_GAIN:.1%}，**停止**（7 月的提升没有在五折上延续）。")
            break
        log_md(f"- {service} 第 {it} 次五折 MAE {new5:.4f}（之前 {ref5:.4f}），确认提升，继续。")
        leaf, frac, mae, ref5 = int(best.min_samples_leaf), float(best.max_features), float(best.mae), new5
    log_md(f"**自动调参 · {service} 结束：** 最终配置 叶节点 {leaf}、特征比例 {frac:g}"
           + (f"，五折 MAE {ref5:.4f}" if ref5 else "") + "。")
    return dict(service=service, min_samples_leaf=leaf, max_features=frac, july_mae=mae, five_fold_mae=ref5)


def run_all(out_root=PROJECT / "results/rf_autotune", services=("fhvhv", "yellow"), n_jobs=-1):
    rows = [tune(s, out_root, n_jobs) for s in services]
    result = pd.DataFrame(rows)
    result.to_csv(Path(out_root) / "final_choice.csv", index=False)
    return result


if __name__ == "__main__":
    print(run_all().to_string(index=False))
