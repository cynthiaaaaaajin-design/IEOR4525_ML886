"""Run paired time, geography, penalty and fleet sensitivity comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from prepare import sha256
from solve import MODELS, OBJECTIVE_TOLERANCE, RepositioningProblem


@dataclass
class Scenario:
    experiment: str
    region: str
    window: str
    penalty: int
    fleet: float
    hours: np.ndarray
    costs: np.ndarray
    supply: np.ndarray
    counts: np.ndarray

    @property
    def key(self):
        return f"{self.experiment}_{self.region}_{self.window}_{self.penalty}_{self.fleet}".replace(" ", "_")


def read_data(local):
    prepared = local / "prepared"
    holdout = local / "evaluation_2024"
    data_dir = prepared / "nyc_taxi_data_v2"
    features = prepared / "features_v2/features.parquet"
    zones = pd.read_csv(data_dir / "zones.csv").sort_values("LocationID")
    fields = ["actual_count", *(f"pred_count_{model}" for model in MODELS)]
    forecasts = pd.read_parquet(holdout / "predictions_2024.parquet", columns=["hour", "zone", *fields])
    forecasts = forecasts.sort_values(["hour", "zone"])
    hours = pd.DatetimeIndex(forecasts.hour.unique())
    ids = zones.LocationID.to_numpy()
    if not np.array_equal(forecasts.zone.to_numpy(), np.tile(ids, len(hours))):
        raise ValueError("Forecasts do not cover the full eligible zone-hour grid.")
    counts = forecasts[fields].to_numpy().reshape(len(hours), len(ids), len(fields))

    panel = pd.read_parquet(data_dir / "zone_hour_panel.parquet", columns=["hour", "zone", "yellow_dropoffs"])
    drops = panel.pivot(index="hour", columns="zone", values="yellow_dropoffs")
    previous = drops.reindex(index=hours - pd.Timedelta(hours=1), columns=ids).to_numpy()

    train = pd.read_parquet(features, columns=["hour", "zone", "yellow_pickups"],
                            filters=[("hour", "<", pd.Timestamp("2024-01-01")),
                                     ("valid_yellow_base", "=", True)])
    if not train.groupby("hour").zone.nunique().eq(len(ids)).all():
        raise ValueError("Supply baseline requires complete eligible training hours.")
    typical = train.groupby([train.hour.dt.dayofweek, train.hour.dt.hour, "zone"]).yellow_pickups.mean()
    typical = typical.unstack("zone").reindex(index=list(zip(hours.dayofweek, hours.hour)), columns=ids).to_numpy()
    if not all(np.isfinite(a).all() and (a >= 0).all() for a in (counts, previous, typical)):
        raise ValueError("Robustness inputs contain missing, nonfinite, or negative values.")

    lat, lon = np.radians(zones[["centroid_lat", "centroid_lon"]].to_numpy()).T
    h = np.sin((lat[:, None] - lat) / 2) ** 2 + (
        np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    )
    distances = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    return zones, hours, counts, previous, typical, distances


def make_scenarios(local, config):
    zones, hours, counts, previous, typical, distances = read_data(local)
    weekend = hours.dayofweek >= 5
    borough = zones.Borough.to_numpy()
    manhattan_positions = borough == "Manhattan"
    evening = ~weekend & (hours.hour >= 17) & (hours.hour < 20)
    original = pd.read_parquet(local / "evaluation_2024/or_inputs.parquet").sort_values(["hour", "zone"])
    reference_supply = None
    reference_costs = None

    def make(experiment, region, window, time_mask, positions, penalties, fleets):
        selected = np.ix_(time_mask, positions)
        volume, drop = typical[selected], previous[selected]
        fleet = volume.sum(axis=1, keepdims=True)
        drop_total = drop.sum(axis=1, keepdims=True)
        # The zero-drop-off fallback preserves the same training-only fleet total.
        supply = np.divide(fleet * drop, drop_total, out=volume.copy(), where=drop_total > 0)
        subcosts = distances[np.ix_(positions, positions)]
        if region == "Manhattan" and reference_costs is not None:
            subcosts = reference_costs
            if np.array_equal(time_mask, evening):
                supply = reference_supply
        for penalty in penalties:
            for multiplier in fleets:
                yield Scenario(experiment, region, window, penalty, multiplier,
                               hours[time_mask].to_numpy(), subcosts, supply * multiplier, counts[selected])

    base = next(make("time", "Manhattan", "weekday_evening_rush", evening, manhattan_positions, [2], [1.0]))
    assert np.array_equal(np.repeat(base.hours, manhattan_positions.sum()), original.hour.to_numpy())
    np.testing.assert_allclose(base.supply.ravel(), original.starting_supply, rtol=0, atol=1e-4)
    reference_supply = original.starting_supply.to_numpy().reshape(base.supply.shape)
    np.testing.assert_array_equal(base.counts.reshape(-1, 3),
                                  original[["actual_count", "pred_count_untuned", "pred_count_tuned_020"]])
    original_costs = pd.read_csv(local / "evaluation_2024/or_movement_costs.csv")
    np.testing.assert_allclose(base.costs.ravel(), original_costs.movement_cost_km, rtol=0, atol=1e-12)
    reference_costs = original_costs.movement_cost_km.to_numpy().reshape(base.costs.shape)

    for day, mask in (("weekday", ~weekend), ("weekend", weekend)):
        for name, start, end in config["time_blocks"]:
            yield from make("time", "Manhattan", f"{day}_{name}",
                            mask & (hours.hour >= start) & (hours.hour < end), manhattan_positions,
                            config["time_experiment"]["penalties"], [1.0])
    for region in config["geography_experiment"]["regions"]:
        positions = borough != "EWR" if region == "NYC five boroughs" else borough == region
        yield from make("geography", region, "weekday_evening_rush", evening, positions,
                        config["geography_experiment"]["penalties"], [1.0])
    for case in make("scenario", "Manhattan", "weekday_evening_rush", evening, manhattan_positions,
                     config["scenario_experiment"]["penalties"], config["scenario_experiment"]["fleet_multipliers"]):
        if not (case.fleet == 1 and case.penalty in config["time_experiment"]["penalties"]):
            yield case


def solve_case(case):
    problem = RepositioningProblem(case.costs, case.penalty)
    records = []
    for hour, supply, counts in zip(case.hours, case.supply, case.counts):
        actual = counts[:, 0]
        row = {"hour": hour, "experiment": case.experiment, "region": case.region,
               "window": case.window, "penalty": case.penalty, "fleet_multiplier": case.fleet,
               "zones": len(supply), "fleet_total": supply.sum(), "actual_total": actual.sum()}
        for position, model in enumerate(MODELS, start=1):
            forecast = counts[:, position]
            try:
                _, assigned, movement, _ = problem.solve(supply, forecast)
            except RuntimeError as exc:
                raise RuntimeError(f"{case.key} at {hour}, {model}: {exc}") from exc
            shortage = np.maximum(actual - assigned, 0).sum()
            row[f"{model}_mae"] = np.abs(actual - forecast).mean()
            row[f"{model}_movement_km"] = movement
            row[f"{model}_shortfall"] = shortage
            row[f"{model}_cost"] = movement + case.penalty * shortage
        records.append(row)
    return pd.DataFrame(records)


def paired_summary(part, config):
    original = part.untuned_cost.to_numpy()
    delta = (part.tuned_020_cost - part.untuned_cost).to_numpy()
    # Block by calendar week to keep within-day and within-week relationships.
    hour = pd.DatetimeIndex(part.hour)
    dates = hour.normalize() - pd.to_timedelta(hour.dayofweek, unit="D")
    blocks = pd.DataFrame({"week": dates, "original": original, "delta": delta}).groupby("week").sum()
    rng = np.random.default_rng(config["common"]["bootstrap_seed"])
    samples = rng.integers(len(blocks), size=(config["common"]["bootstrap_repetitions"], len(blocks)))
    pct = 100 * blocks.delta.to_numpy()[samples].sum(axis=1) / blocks.original.to_numpy()[samples].sum(axis=1)
    low, high = np.quantile(pct, [0.025, 0.975])
    return {
        "hours": len(part), "zones": part.zones.iloc[0], "weekly_blocks": len(blocks),
        "cost_delta_percent": 100 * delta.sum() / original.sum(),
        "cost_delta_percent_weekly_boot_low": low, "cost_delta_percent_weekly_boot_high": high,
        "mean_cost_untuned": original.mean(), "mean_cost_tuned": part.tuned_020_cost.mean(),
        "mean_cost_difference": delta.mean(),
        "mean_shortfall_difference": (part.tuned_020_shortfall - part.untuned_shortfall).mean(),
        "mean_movement_km_difference": (part.tuned_020_movement_km - part.untuned_movement_km).mean(),
        "forecast_mae_change_percent": 100 * (part.tuned_020_mae.sum() / part.untuned_mae.sum() - 1),
        "tuned_lower_cost_hours": (delta < -OBJECTIVE_TOLERANCE).sum(),
        "tied_cost_hours": (np.abs(delta) <= OBJECTIVE_TOLERANCE).sum(),
        "tuned_higher_cost_hours": (delta > OBJECTIVE_TOLERANCE).sum(),
    }


def check_primary(data, local):
    primary = pd.read_csv(local / "or_results_2024/hourly_results.csv", parse_dates=["hour"])
    check = data[(data.experiment == "time") & (data.window == "weekday_evening_rush")]
    for model in MODELS:
        expected = primary[primary.model.eq(model)].set_index(["penalty", "hour"]).sort_index()
        actual = check.set_index(["penalty", "hour"]).sort_index()
        assert expected.index.equals(actual.index)
        np.testing.assert_allclose(expected.realized_cost, actual[f"{model}_cost"], rtol=0, atol=1e-4)


def input_identity(local, protocol):
    files = [
        "evaluation_2024/predictions_2024.parquet", "evaluation_2024/or_inputs.parquet",
        "evaluation_2024/or_movement_costs.csv", "prepared/nyc_taxi_data_v2/zones.csv",
        "prepared/nyc_taxi_data_v2/zone_hour_panel.parquet", "prepared/features_v2/features.parquet",
    ]
    return {"protocol_sha256": sha256(protocol),
            "robustness_script_sha256": sha256(Path(__file__)),
            "solver_sha256": sha256(Path(__file__).with_name("solve.py")),
            "data_sha256": {name: sha256(local / name) for name in files}}


def run(local, output, workers):
    start = perf_counter()
    protocol = Path(__file__).with_name("robustness_protocol.json")
    config = json.loads(protocol.read_text())
    output.mkdir(parents=True, exist_ok=True)
    checks = output / "checkpoints"
    checks.mkdir(exist_ok=True)
    identity = input_identity(local, protocol)
    identity_path = output / "inputs.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Input files or protocol changed. Choose a new robustness output directory.")
    else:
        if any(checks.glob("*.parquet")):
            raise ValueError("The existing checkpoints have no input identity. Choose a new output directory.")
        staged = identity_path.with_suffix(".tmp")
        staged.write_text(json.dumps(identity, indent=2) + "\n")
        staged.replace(identity_path)
    cases = list(make_scenarios(local, config))
    print(f"Prepared {len(cases)} scenarios across time, geography, penalties, and fleet assumptions.", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for case in cases:
            path = checks / f"{case.key}.parquet"
            if not path.exists():
                pending[pool.submit(solve_case, case)] = path
        for future in as_completed(pending):
            path = pending[future]
            rows = future.result()
            staged = path.with_suffix(".tmp")
            rows.to_parquet(staged, index=False)
            staged.replace(path)
            print(f"Completed {path.stem} · {len(rows):,} hours.", flush=True)
    data = pd.concat([pd.read_parquet(checks / f"{case.key}.parquet") for case in cases], ignore_index=True)
    keys = ["experiment", "region", "window", "penalty", "fleet_multiplier"]
    if data.duplicated(keys + ["hour"]).any() or len(data) != sum(len(case.hours) for case in cases):
        raise ValueError("Scenario output is incomplete or overlapping.")
    check_primary(data, local)
    data.to_parquet(output / "paired_hourly_results.parquet", index=False)

    results = []
    for key, part in data.groupby(keys, sort=False):
        results.append({**dict(zip(keys, key)), **paired_summary(part, config)})
    time = data[data.experiment.eq("time")]
    for penalty, part in time.groupby("penalty"):
        for window, selected in (("all_weekdays", part[part.hour.dt.dayofweek.lt(5)]),
                                 ("all_weekends", part[part.hour.dt.dayofweek.ge(5)]),
                                 ("all_hours", part)):
            results.append({"experiment": "pooled_time", "region": "Manhattan", "window": window,
                            "penalty": penalty, "fleet_multiplier": 1.0, **paired_summary(selected, config)})
    pd.DataFrame(results).to_csv(output / "summary.csv", index=False)
    (output / "verification.json").write_text(json.dumps({
        "scenario_count": len(cases), "paired_hourly_rows": len(data), "allocation_count": 2 * len(data),
        "unique_manhattan_hours": time.hour.nunique(), "matched_primary_costs": True,
        "constraints_and_objective_checked_per_allocation": True,
        "robustness_protocol_sha256": sha256(protocol), "wall_seconds": perf_counter() - start
    }, indent=2) + "\n")
    print(f"Verified {len(data):,} paired hourly results.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.local.resolve(), args.output.resolve(), args.workers)
