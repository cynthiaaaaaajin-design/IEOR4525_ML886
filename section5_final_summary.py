"""Audit and summarize the separately published 2024 holdout (no refitting).

Annual metrics pool rows; 2023 validation equal-fold means are never combined
with them. Row-level final predictions are local to the original final runner.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from section5_evaluation import (ROOT, MODELS, SERVICES, METRICS, digest,
                                 plot_groups, source_model)


def audit_final(source):
    source = Path(source)
    metrics = pd.read_csv(source / "metrics_2024.csv")
    groups = pd.read_csv(source / "error_breakdowns_2024.csv", dtype={"group": str})
    coverage = pd.read_csv(source / "coverage_2024.csv")
    config = json.loads((source / "run_config.json").read_text())
    verification = json.loads((source / "verification.json").read_text())
    split = config["split"]
    if (pd.Timestamp(split["train_end"]) != pd.Timestamp("2024-01-01")
            or pd.Timestamp(split["eval_start"]) != pd.Timestamp("2024-01-01")
            or pd.Timestamp(split["eval_end"]) != pd.Timestamp("2025-01-01")):
        raise ValueError("Expected frozen 2023 refit and full 2024 holdout.")
    pairs = list(metrics[["service", "model"]].itertuples(index=False, name=None))
    expected = {(s, m) for s in SERVICES for m in MODELS}
    if len(pairs) != len(set(pairs)) or set(pairs) != expected:
        raise ValueError("Final results require exactly five models per service.")
    if not np.isfinite(metrics[list(METRICS)].to_numpy()).all():
        raise ValueError("Nonfinite final metrics.")
    if groups.duplicated(["service", "model", "dimension", "group"]).any():
        raise ValueError("Duplicate final group summaries.")
    for service in SERVICES:
        part = metrics.loc[metrics.service.eq(service)]
        row = coverage.set_index("service").loc[service]
        if not part.n.eq(row.test_rows).all() or not part.train_rows.eq(row.train_rows).all():
            raise ValueError("Final sample counts disagree with coverage.")
        check = verification["annual_metrics_recomputed"][service]
        if not check["zone_hour_keys_unique"] or check["test_months"] != 12:
            raise ValueError("Upstream final verification incomplete.")
        if check["zone_hours"] != row.test_rows:
            raise ValueError("Final verification sample count disagrees.")
        for model in MODELS:
            target = part.set_index("model").loc[model]
            for dimension in ("borough", "hour_of_day", "demand_level", "busy", "month"):
                g = groups.loc[groups.service.eq(service) & groups.model.eq(model) & groups.dimension.eq(dimension)]
                if g.empty or g.n.sum() != target.n or g.mase_n.sum() != target.mase_n:
                    raise ValueError("Final group coverage does not reconcile with annual counts.")
                if dimension == "month" and set(g.group) != {f"2024-{m:02d}" for m in range(1, 13)}:
                    raise ValueError("Final monthly summaries must cover all twelve months.")
                reconstructed = [np.average(g.mae, weights=g.n),
                                 np.sqrt(np.average(g.rmse ** 2, weights=g.n)),
                                 (g.mase.fillna(0) * g.mase_n).sum() / g.mase_n.sum()]
                if not np.allclose(reconstructed, target[list(METRICS)].to_numpy(float), rtol=1e-7, atol=1e-8):
                    raise ValueError("Final subgroup statistics fail annual reconciliation.")
    return metrics, groups, coverage


def summarize_final(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError("Choose a new final-summary output folder.")
    metrics, groups, coverage = audit_final(source)
    output.mkdir(parents=True)
    metrics["mae_rank"] = metrics.groupby("service").mae.rank(method="min")
    metrics.to_csv(output / "annual_metrics.csv", index=False)
    coverage.to_csv(output / "coverage.csv", index=False)
    groups.to_csv(output / "group_errors.csv", index=False)
    monthly = groups.loc[groups.dimension.eq("month")]
    monthly.loc[monthly.groupby(["service", "group"]).mae.idxmin()].to_csv(output / "monthly_winners.csv", index=False)
    plot_groups(groups, output, "final_2024")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, service in zip(axes, SERVICES):
        for model in MODELS:
            p = monthly.loc[monthly.service.eq(service) & monthly.model.eq(model)].sort_values("group")
            ax.plot(p.group.str[-2:], p.mae, label=model, linestyle="--" if model == "lasso" else "-")
        ax.set(title=service.upper(), xlabel="2024 test month", ylabel="MAE (pickups per zone-hour)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Independent 2024 holdout · monthly accuracy")
    fig.savefig(output / "monthly_mae.png", dpi=160)
    plt.close(fig)
    files = ["metrics_2024.csv", "error_breakdowns_2024.csv", "coverage_2024.csv", "run_config.json", "verification.json"]
    (output / "audit.json").write_text(json.dumps({
        "scope": "Published 2024 test summaries; no fitting or hyperparameter changes",
        "aggregation": "Annual scores pool rows; monthly scores shown separately",
        "annual_group_reconciliation_passed": True,
        "row_identity": "Relies on the upstream final runner and its committed verification; raw final predictions not included here",
        "not_available_from_summaries": ["signed bias", "Manhattan weekday evening intersection", "zone-relative busy thresholds"],
        "models": {s: {m: source_model(s, m) for m in MODELS} for s in SERVICES},
        "source_hashes": {name: digest(source / name) for name in files},
    }, indent=2) + "\n")
    return metrics, groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "section5_results/final_2024")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(summarize_final(args.source, args.output_dir)[0].to_string(index=False))
