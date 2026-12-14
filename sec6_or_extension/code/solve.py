"""Compare hourly Yellow Taxi repositioning plans on the prepared 2024 inputs."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import __version__ as scipy_version
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baseline_models import atomic_output_directory
from prepare import sha256

MODELS = ("untuned", "tuned_020")
EXAMPLE_HOUR = pd.Timestamp("2024-01-02 18:00")
TOLERANCE = 1e-6
TIE_OBJECTIVE_SLACK = 1e-5
OBJECTIVE_TOLERANCE = 1e-4
SOLVER_OPTIONS = {"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8}


class RepositioningProblem:
    """Fixed network and objective for one shortage penalty."""

    def __init__(self, costs, penalty, prune=True):
        self.n = len(costs)
        self.penalty = penalty
        # Staying is free. Replacing a move costing at least the penalty by
        # staying increases shortage by at most one unit per vehicle. At equal
        # primary cost, leaving the vehicle in place wins the second objective.
        self.origin, self.destination = np.nonzero(costs < penalty if prune else np.ones_like(costs))
        self.distance = costs[self.origin, self.destination]
        self.moves = self.origin != self.destination
        n_arcs = len(self.origin)
        columns = np.arange(n_arcs)
        coefficients = np.ones(n_arcs)
        outgoing = csr_matrix((coefficients, (self.origin, columns)), shape=(self.n, n_arcs))
        incoming = csr_matrix((coefficients, (self.destination, columns)), shape=(self.n, n_arcs))
        self.supply = hstack([outgoing, csr_matrix((self.n, self.n))], format="csr")
        self.demand = -hstack([incoming, eye(self.n)], format="csr")
        self.cost = np.r_[self.distance, np.full(self.n, penalty)]
        self.move_count = np.r_[self.moves.astype(float), np.zeros(self.n)]
        self.tie_constraints = vstack([self.demand, csr_matrix(self.cost)], format="csr")

    def solve(self, supply, forecast):
        primary = linprog(self.cost, A_ub=self.demand, b_ub=-forecast,
                          A_eq=self.supply, b_eq=supply, method="highs-ds", options=SOLVER_OPTIONS)
        if not primary.success:
            raise RuntimeError(f"Primary LP failed: {primary.message}")
        tied = linprog(self.move_count, A_ub=self.tie_constraints,
                       b_ub=np.r_[-forecast, primary.fun + TIE_OBJECTIVE_SLACK],
                       A_eq=self.supply, b_eq=supply,
                       method="highs-ds", options=SOLVER_OPTIONS)
        if not tied.success:
            raise RuntimeError(f"Tie-breaking LP failed: {tied.message}")
        if np.any(tied.x < -TOLERANCE):
            raise RuntimeError("Solver returned a negative allocation or shortfall.")
        flow = np.maximum(tied.x[:-self.n], 0)
        sent = np.bincount(self.origin, weights=flow, minlength=self.n)
        assigned = np.bincount(self.destination, weights=flow, minlength=self.n)
        forecast_shortfall = np.maximum(forecast - assigned, 0)
        movement = float(self.distance @ flow)
        objective = movement + self.penalty * forecast_shortfall.sum()
        supply_error = np.abs(sent - supply).max()
        shortfall_error = np.abs(forecast_shortfall - tied.x[-self.n:]).max()
        objective_error = abs(objective - primary.fun)
        if max(supply_error, shortfall_error) > TOLERANCE or objective_error > OBJECTIVE_TOLERANCE:
            raise RuntimeError(
                f"Allocation residuals exceeded tolerance: supply={supply_error:g}, "
                f"shortfall={shortfall_error:g}, objective={objective_error:g}."
            )
        return flow, assigned, movement, forecast_shortfall


def load_data(input_dir):
    protocol = Path(__file__).with_name("protocol.json")
    run = json.loads((input_dir / "run_config.json").read_text())
    if sha256(protocol) != run["protocol_sha256"]:
        raise ValueError("The OR protocol differs from the one used to create the inputs.")
    penalties = json.loads(protocol.read_text())["or"]["unmet_penalties"]
    zones = pd.read_csv(input_dir / "or_zones.csv").sort_values("zone").reset_index(drop=True)
    zone_ids = zones.zone.to_numpy()
    distances = pd.read_csv(input_dir / "or_movement_costs.csv")
    costs = distances.pivot(index="origin_zone", columns="destination_zone", values="movement_cost_km")
    if list(costs.index) != list(zone_ids) or list(costs.columns) != list(zone_ids):
        raise ValueError("Movement costs must cover the exact OR zone set.")
    costs = costs.to_numpy()
    if not (np.isfinite(costs).all() and (costs >= 0).all() and (costs.diagonal() == 0).all()):
        raise ValueError("Movement costs must be finite, nonnegative, and zero for staying.")

    data = pd.read_parquet(input_dir / "or_inputs.parquet").sort_values(["hour", "zone"])
    fields = ["starting_supply", "actual_count", *(f"pred_count_{m}" for m in MODELS)]
    values = data[fields].to_numpy()
    if (data.empty or data.hour.isna().any() or data.duplicated(["hour", "zone"]).any()
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError("Missing, duplicate, nonfinite, or negative demand/supply inputs.")
    if data.hour.nunique() != run["or_input_summary"]["retained_hours"]:
        raise ValueError("The input hour count disagrees with the holdout run.")
    if EXAMPLE_HOUR not in set(data.hour):
        raise ValueError("The preselected January 2 example hour is missing.")
    return data, zone_ids, costs, penalties


def write_outputs(output, records, zone_frames, flow_frames, input_dir, start):
    hourly = pd.DataFrame(records)
    outcomes = ["move_vehicle_km", "moved_vehicles", "observed_shortfall", "realized_cost"]
    hourly.to_csv(output / "hourly_results.csv", index=False)
    summary = hourly.groupby(["penalty", "model"], sort=False).agg(
        hours=("hour", "size"),
        avg_moved_vehicles=("moved_vehicles", "mean"),
        avg_move_vehicle_km=("move_vehicle_km", "mean"),
        avg_observed_shortfall=("observed_shortfall", "mean"),
        avg_realized_cost=("realized_cost", "mean"),
    ).reset_index()
    summary.to_csv(output / "scenario_summary.csv", index=False)

    paired = hourly.pivot(index=["penalty", "hour"], columns="model", values=outcomes)
    delta = paired.xs("tuned_020", level="model", axis=1) - paired.xs("untuned", level="model", axis=1)
    delta = delta.rename(columns=lambda column: f"delta_{column}").reset_index()
    delta.to_csv(output / "hourly_tuned_minus_untuned.csv", index=False)
    comparisons = delta.groupby("penalty", sort=False).agg(
        hours=("hour", "size"),
        mean_delta_move_vehicle_km=("delta_move_vehicle_km", "mean"),
        mean_delta_shortfall=("delta_observed_shortfall", "mean"),
        mean_delta_cost=("delta_realized_cost", "mean"),
        tuned_lower_cost_hours=("delta_realized_cost", lambda x: x.lt(-OBJECTIVE_TOLERANCE).sum()),
        tied_cost_hours=("delta_realized_cost", lambda x: x.abs().le(OBJECTIVE_TOLERANCE).sum()),
        tuned_higher_cost_hours=("delta_realized_cost", lambda x: x.gt(OBJECTIVE_TOLERANCE).sum()),
    ).reset_index()
    baseline_cost = summary.loc[summary.model.eq("untuned")].set_index("penalty").avg_realized_cost
    comparisons["mean_cost_change_percent"] = (
        100 * comparisons.mean_delta_cost / comparisons.penalty.map(baseline_cost)
    )
    comparisons.to_csv(output / "paired_summary.csv", index=False)

    pd.concat(zone_frames, ignore_index=True).to_parquet(output / "zone_allocations.parquet", index=False)
    flows = pd.concat(flow_frames, ignore_index=True)
    flows.to_parquet(output / "allocation_flows.parquet", index=False)
    hourly.loc[hourly.hour.eq(EXAMPLE_HOUR)].to_csv(output / "example_hour_metrics.csv", index=False)
    sample = flows.loc[flows.hour.eq(EXAMPLE_HOUR) & flows.origin_zone.ne(flows.destination_zone)]
    names = pd.read_csv(input_dir / "or_zones.csv").set_index("zone").zone_name
    sample = sample.assign(origin_name=sample.origin_zone.map(names),
                           destination_name=sample.destination_zone.map(names))
    sample.sort_values(["penalty", "model", "vehicles"], ascending=[True, True, False]).to_csv(
        output / "example_hour_moves.csv", index=False
    )
    provenance = {
        "solver": "SciPy linprog HiGHS dual simplex, lexicographic objective",
        "scipy_version": scipy_version,
        "solver_script_sha256": sha256(Path(__file__)),
        "capacity_per_vehicle": 1,
        "primary_objective": "vehicle-km plus penalty times predicted shortfall",
        "secondary_objective": "minimum relocated vehicles within numerical slack of primary optimum",
        "hours": int(hourly.hour.nunique()), "solutions": len(hourly),
        "comparison_tolerance": OBJECTIVE_TOLERANCE,
        "tie_objective_slack": TIE_OBJECTIVE_SLACK,
        "objective_verification_tolerance": OBJECTIVE_TOLERANCE,
        "solver_options": SOLVER_OPTIONS,
        "example_hour": str(EXAMPLE_HOUR),
        "example_rule": "Earliest eligible nonholiday weekday at 18:00, chosen before solving.",
        "input_hashes": {name: sha256(input_dir / name) for name in [
            "or_inputs.parquet", "or_zones.csv", "or_movement_costs.csv", "run_config.json"
        ]},
        "wall_seconds": perf_counter() - start,
    }
    (output / "or_run_config.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary.to_string(index=False), flush=True)
    print(comparisons.to_string(index=False), flush=True)


def run(input_dir, destination):
    start = perf_counter()
    data, zones, costs, penalties = load_data(input_dir)
    problems = {penalty: RepositioningProblem(costs, penalty) for penalty in penalties}
    records, zone_frames, flow_frames = [], [], []
    groups = data.groupby("hour", sort=True)

    with atomic_output_directory(destination) as output:
        for count, (hour, rows) in enumerate(groups, start=1):
            if not np.array_equal(rows.zone.to_numpy(), zones):
                raise ValueError(f"Incomplete or misaligned zones at {hour}.")
            supply = rows.starting_supply.to_numpy()
            actual = rows.actual_count.to_numpy()
            for penalty, problem in problems.items():
                for model in MODELS:
                    forecast = rows[f"pred_count_{model}"].to_numpy()
                    try:
                        flow, assigned, movement, projected = problem.solve(supply, forecast)
                    except RuntimeError as error:
                        raise RuntimeError(f"{hour} · penalty {penalty} · {model}: {error}") from error
                    observed = np.maximum(actual - assigned, 0)
                    ids = {"hour": hour, "penalty": penalty, "model": model}
                    records.append({
                        **ids, "forecast_mae": np.abs(forecast - actual).mean(),
                        "forecast_shortfall": projected.sum(), "observed_shortfall": observed.sum(),
                        "observed_served": actual.sum() - observed.sum(), "move_vehicle_km": movement,
                        "moved_vehicles": flow[problem.moves].sum(),
                        "predicted_cost": movement + penalty * projected.sum(),
                        "realized_cost": movement + penalty * observed.sum(),
                    })
                    zone_frames.append(pd.DataFrame({
                        **ids, "zone": zones, "starting_supply": supply, "forecast_pickups": forecast,
                        "actual_pickups": actual, "assigned_vehicles": assigned,
                        "predicted_shortfall": projected, "observed_shortfall": observed,
                    }))
                    used = flow > 0
                    flow_frames.append(pd.DataFrame({
                        **ids, "origin_zone": zones[problem.origin[used]],
                        "destination_zone": zones[problem.destination[used]], "vehicles": flow[used],
                        "distance_km": problem.distance[used],
                    }))
            if count % 100 == 0 or count == groups.ngroups:
                print(f"Solved {count}/{groups.ngroups} hours ({len(records)} allocations).", flush=True)
        write_outputs(output, records, zone_frames, flow_frames, input_dir, start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.input_dir.resolve(), args.output.resolve())
