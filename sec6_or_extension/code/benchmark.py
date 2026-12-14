"""Score staying in place alongside the two saved repositioning policies."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baseline_models import atomic_output_directory
from prepare import sha256
from solve import EXAMPLE_HOUR, OBJECTIVE_TOLERANCE


def evaluate(input_dir, solution_dir, destination):
    inputs = input_dir / "or_inputs.parquet"
    provenance = json.loads((solution_dir / "or_run_config.json").read_text())
    if sha256(inputs) != provenance["input_hashes"][inputs.name]:
        raise ValueError("The no-reposition benchmark requires the inputs used by the solver.")

    zone_hour = pd.read_parquet(inputs, columns=["hour", "zone", "actual_count", "starting_supply"])
    no_move = (zone_hour.actual_count - zone_hour.starting_supply.astype(float)).clip(lower=0)
    no_move = no_move.groupby(zone_hour.hour).sum()
    hourly = pd.read_csv(solution_dir / "hourly_results.csv", parse_dates=["hour"])
    fields = ["observed_shortfall", "move_vehicle_km", "realized_cost"]
    rows, diagnostics, benchmark_hours = [], [], []
    for penalty, part in hourly.groupby("penalty"):
        paired = part.pivot(index="hour", columns="model", values=[*fields, "forecast_mae"])
        if not paired.index.equals(no_move.index) or paired.isna().any().any():
            raise ValueError(f"Forecast policies and no-reposition hours differ at penalty {penalty}.")
        stay_cost = penalty * no_move
        benchmark_hours.append(pd.DataFrame({
            "hour": no_move.index, "penalty": penalty, "observed_shortfall": no_move.to_numpy(),
            "move_vehicle_km": 0, "realized_cost": stay_cost.to_numpy(),
        }))
        rows.append({"penalty": penalty, "policy": "no_reposition", "hours": len(paired),
                     "avg_observed_shortfall": no_move.mean(), "avg_move_vehicle_km": 0,
                     "avg_realized_cost": stay_cost.mean(), "cost_change_vs_no_reposition_percent": 0,
                     "lower_cost_hours_vs_no_reposition": 0})
        for model in ("untuned", "tuned_020"):
            policy = paired.xs(model, axis=1, level="model")
            rows.append({
                "penalty": penalty, "policy": model, "hours": len(policy),
                **{f"avg_{field}": policy[field].mean() for field in fields},
                "cost_change_vs_no_reposition_percent": 100 * (policy.realized_cost.sum() / stay_cost.sum() - 1),
                "lower_cost_hours_vs_no_reposition": int(
                    policy.realized_cost.lt(stay_cost - OBJECTIVE_TOLERANCE).sum()
                ),
            })
        improved = paired["forecast_mae"].tuned_020.lt(paired["forecast_mae"].untuned)
        costs = paired["realized_cost"]
        change = (costs.tuned_020 - costs.untuned) / costs.untuned
        diagnostics.append({
            "penalty": penalty, "hours": len(paired), "tuned_lower_mae_hours": int(improved.sum()),
            "lower_mae_but_higher_cost_hours": int(
                (improved & costs.tuned_020.gt(costs.untuned + OBJECTIVE_TOLERANCE)).sum()
            ),
            "example_hour": str(EXAMPLE_HOUR),
            "example_hours_with_equal_or_larger_cost_reduction": int(change.le(change.loc[EXAMPLE_HOUR]).sum()),
        })

    with atomic_output_directory(destination) as out:
        pd.DataFrame(rows).to_csv(out / "evaluation_summary.csv", index=False)
        pd.concat(benchmark_hours).to_csv(out / "hourly_no_reposition.csv", index=False)
        (out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--solution-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.input_dir, args.solution_dir, args.output)
