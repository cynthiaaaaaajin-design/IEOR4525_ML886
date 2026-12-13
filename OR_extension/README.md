# Yellow Taxi XGBoost OR extension

## Problem statement

Does a more accurate next-hour Yellow Taxi demand forecast lead to better vehicle repositioning during Manhattan's weekday evening commute? We use 17:00 to 20:00 New York time as the study window for the evening rush. For each eligible hour in that window in 2024, estimate the available fleet in the 69 TLC zones classified as Manhattan. Allocate those vehicles across the zones to minimize movement cost plus a penalty for forecast pickups left unmet. Treat each hour independently and give each allocated vehicle one pickup opportunity in its destination zone.

Solve the same problem with the untuned XGBoost forecast and the tuned trial 020 forecast, both based on the published own-service `yellow_base` predictors. Hold the starting fleet and distance-based movement costs fixed within each comparison. Repeat the comparison with shortage penalties of 2 and 5 cost units per pickup. After optimizing, use observed pickups to compare realized shortage, movement distance, and total cost across the 735 eligible hours.

## Main finding

**Repositioning reduced simulated cost on average, and tuning the demand forecast added a smaller benefit.** Relative to keeping vehicles in place, trial 020 reduced cost by **2.37%** at penalty 2 and **11.28%** at penalty 5. Relative to repositioning with the untuned forecast, it reduced cost by **0.50% to 0.59%**, alongside a **4.75%** reduction in forecast MAE. At penalty 5, the tuned allocation still cost more in **142 of the 562 hours** when the tuned forecast had lower MAE. The small average cost reductions persisted across all eligible Manhattan hours and in the joint five-borough evening comparison under the assumed supply and movement costs.

Review the [2024 model scores](summary_tables/forecast_holdout_2024.csv), [three-policy OR evaluation](summary_tables/primary_or_policy_evaluation.csv), [paired hourly win counts](summary_tables/primary_or_paired_summary.csv), and [robustness comparisons](summary_tables/robustness_scenarios.csv) without regenerating the local prediction and allocation files.

## OR study design

The study covers Manhattan weekday hours starting at 17:00, 18:00, and 19:00 local time. The two forecasts and two shortage penalties yield 2,940 allocations across 735 eligible hours.

### Data and validation

The generated files are under `local/evaluation_2024/`. The input audit is in `local/or_readiness_audit.json`.

| Data category | Coverage and contents | File |
| --- | --- | --- |
| Full holdout | 2,165,542 eligible 2024 zone–hour rows with both XGBoost forecasts, observed pickups, and training-only MASE scales | `predictions_2024.parquet` |
| OR demand and outcomes | 50,715 rows covering the same 69 Manhattan zones in each of 735 retained hours. Each row has both forecasts and the observed pickup count. | `or_inputs.parquet` |
| Starting supply | The same 50,715 rows include prior-hour drop-offs, assumed starting vehicles by zone, and the total assumed fleet for that hour. | `or_inputs.parquet` |
| Zones and movement costs | 69 zone IDs and centroids, and 4,761 directed origin–destination pairs including the 69 same-zone choices | `or_zones.csv`, `or_movement_costs.csv` |
| Exclusions | 51 of 786 candidate hours excluded before prediction. Of these, 30 were affected by daylight-saving changes in the required history, and 21 lacked required weather observations. Observed pickup counts exist for all 51 hours. | `or_excluded_hours.csv` |
| Model provenance | Annual and monthly holdout scores, actual model settings, feature hashes, and the 2023 selection-input fingerprint | `metrics_2024.csv`, `metrics_2024_monthly.csv`, `run_config.json` |

The audit matched both forecast columns on the same zone–hour keys, checked observed pickups and prior-hour drop-offs against the prepared panel, verified that zone-level supply sums to the hourly fleet, and checked the entire movement matrix. Every retained hour has all 69 zones and complete, finite, nonnegative inputs. A no-movement allocation with shortage variables satisfies the constraints in every retained hour.

### Allocation rules and scenarios

| Item | Rule and rationale |
| --- | --- |
| Forecast demand $d_z$ | Solve once with untuned XGBoost and once with trial 020 for each hour and scenario. The forecasts set demand. Observed pickups are reserved for scoring the completed allocations. |
| Starting supply $s_i$ | Estimate the hourly fleet from 2023 mean Manhattan pickups for the same weekday and hour. Allocate that fleet using the previous hour's drop-off shares. Use historical zone pickup shares if all prior-hour drop-offs are zero. This is a proxy for available vehicles. |
| Movement cost $c_{i,z}$ | Charge one cost unit per kilometer of great-circle distance between the two zone centroids. Charge zero for staying in the origin zone. Interzone cost uses the full centroid-to-centroid distance as a proxy. |
| Shortage penalty $\rho$ | Run both **2** and **5** cost units per unmet pickup. These are scenario choices that value one extra pickup at the cost of moving one vehicle 2 km or 5 km, respectively. |
| Hour and route rules | Solve the 69 zones jointly, one hour at a time. Allow all pairs in the distance matrix and continuous allocations. Keep unused vehicles in their origin zones. The model assumes relocated vehicles can serve within the hour and uses a fresh starting fleet for the next hour. |
| Tie-breaking and scoring | Minimize movement cost plus the predicted shortage penalty. Among equal-cost allocations, prefer fewer vehicles moved between zones. Recompute unmet pickups from the observed counts and report movement distance, realized shortfall, and total cost. Compare the forecast variants within each penalty scenario. |

### Objective and constraints

In each hour, $x_{i,z}$ is the vehicle allocation from origin $i$ to destination $z$, and $u_z$ is the unserved forecast demand in zone $z$. The assignment's linear program is

$$
\begin{aligned}
\min_{x,u}\quad & \sum_{i,z} c_{i,z}x_{i,z} + \rho\sum_z u_z \\
\text{subject to}\quad & \sum_z x_{i,z} \le s_i && \text{for every origin } i, \\
& \sum_i x_{i,z} + u_z \ge d_z && \text{for every destination } z, \\
& x_{i,z}\ge 0,\quad u_z\ge 0. &&
\end{aligned}
$$

The first constraint limits allocations to the available vehicles. The second records any forecast demand above assigned capacity as shortage at the optimum. Allocations and shortage are continuous. The solver implements the supply limit as an equality by recording every nonrelocated vehicle in $x_{i,i}$. Since staying costs zero and surplus capacity is allowed, this preserves the primary optimum and ensures the full fleet is counted when scoring observed demand.

### Capacity assumption

The primary experiment treats each vehicle placed at the start of an hour as one pickup opportunity in its assigned zone. This one-to-one capacity matches the assignment's single-hour model and keeps the supply assumptions identical across forecasts.

During the OR hours, completed Yellow rides ending in Manhattan averaged 16.07 minutes of passenger travel. A vehicle can serve several trips in an hour, but the next pickup depends on the previous drop-off location, subsequent availability, and time spent waiting or driving empty. The one-pickup rule represents the capacity credited to the start-of-hour allocation. A model of successive trips would need to track drop-off locations and when vehicles become available again.

With a fixed capacity of $q$ pickups per placed vehicle, the constraint becomes $q\sum_i x_{i,z} + u_z \ge d_z$ and retains the same set of decision variables. Starting supply here is already scaled to historical pickups. Setting $q=2$ while keeping that supply fixed would double effective system capacity. Both penalty scenarios use $q=1$.

## Frozen forecast evaluation

- Select by equal-weight mean count-scale MAE over the July–November 2023 validation folds. Use the existing untuned 100-round specification and trial 020 at 385 rounds, the median of its five recorded best-round counts. The choices and OR scenarios are in [protocol.json](protocol.json).
- Refit each fixed specification on eligible January–December 2023 observations and score the same eligible 2024 zone–hour keys. Use observed history from before the forecast hour, including earlier 2024 hours. Annual metrics are pooled across retained rows. MASE uses 2023 training-only zone scales and omits undefined scales.

## 2024 holdout results

Both models used 2,040,091 eligible 2023 training rows and the same 2,165,542 eligible 2024 test rows. The expanded input reproduced the keyed fingerprint of all 1,848,890 selection-era rows from the original Yellow export.

| Model | MAE | RMSE | MASE | Fit time | Prediction time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untuned XGBoost | 2.8134 | 9.2729 | 1.3105 | 5.2 s | 1.2 s |
| Tuned XGBoost, trial 020 | 2.7084 | 8.8240 | 1.2734 | 23.9 s | 7.4 s |

Trial 020 reduced pooled MAE by 3.73%, RMSE by 4.84%, and MASE by 2.82%. Each metric was lower in all twelve test months. On the OR subset, MAE was 12.9631 for the untuned forecast and 12.3476 for trial 020.

## OR results

### Evaluation design

Score three policies on the same 735 hours and starting vehicles. The **no-reposition** reference keeps each vehicle in its origin zone, incurs zero movement cost, and leaves any observed pickups above local capacity unmet. The other two policies optimize using the untuned or trial 020 forecast. Score all three against observed pickups by adding vehicle-km to the penalty times unmet pickups. The no-reposition reference was added after review using the same saved supply and observations.

Comparing either optimized policy with no reposition measures the value of reallocating the fleet under the simulated conditions. Comparing the two optimized policies measures the additional value of the tuned forecast. Compare costs within each penalty because the penalty determines the value assigned to a shortage.

| Shortage penalty | Policy | Mean vehicle-km moved per hour | Mean unmet observed pickups per hour | Mean realized cost per hour |
| ---: | --- | ---: | ---: | ---: |
| 2 | No reposition | 0.00 | 1,407.05 | 2,814.09 |
| 2 | Untuned XGBoost | 382.17 | 1,189.49 | 2,761.15 |
| 2 | Trial 020 | 379.52 | 1,183.97 | 2,747.46 |
| 5 | No reposition | 0.00 | 1,407.05 | 7,035.23 |
| 5 | Untuned XGBoost | 818.08 | 1,092.12 | 6,278.68 |
| 5 | Trial 020 | 824.53 | 1,083.47 | 6,241.90 |

Compared with no reposition, the tuned policy reduced average cost by **2.37%** at penalty 2 and **11.28%** at penalty 5. Its additional savings over the untuned policy were **0.50%** and **0.59%**, respectively. Compared with the untuned policy, trial 020 used slightly less distance at penalty 2 and slightly more at penalty 5 while reducing average shortage in both cases.

Trial 020 had lower realized cost than the untuned policy in **464 of 735 hours** at penalty 2 and **471 of 735 hours** at penalty 5. Forecast MAE improved in **562 hours**. Of those hours, realized cost rose in **150** at penalty 2 and **142** at penalty 5.

The [robustness analysis](robustness_results.md) extends the comparison to all eligible Manhattan hours, other boroughs, a joint five-borough network, and alternate penalties and fleet sizes. Average cost fell in all 40 scenario comparisons, though some borough intervals included zero and individual hours could favor either forecast.

### Example allocation

The example is January 2, 2024, at 18:00, the earliest eligible nonholiday weekday at that hour. The hour was selected before solving. At penalty 5, the untuned forecast moved **46.13** vehicle equivalents from Sutton Place/Turtle Bay North to Midtown East, and trial 020 moved **69.60** along the same route. Across all 69 zones, the tuned allocation used 96.61 vehicle-km instead of 69.11, while unmet observed pickups fell from 71.71 to 18.90. Realized cost fell from **427.65 to 191.09**, a **55.32%** reduction and the largest proportional reduction among the 735 hours at this penalty. This example illustrates a route change. The average reduction at penalty 5 was **0.59%**.

### Solver and verification

The solver first minimizes predicted cost, then minimizes interzone moves within $10^{-5}$ cost units of that optimum. Recording all unused vehicles as same-zone allocations conserves the starting fleet and leaves the primary cost unchanged. The solver removes any interzone link whose cost is at least the shortage penalty because staying in the origin increases the destination shortage by at most one unit per vehicle and also wins the tie-break at equal cost.

Verification rebuilt the allocation totals, movement costs, and observed shortfalls from the saved flows for all **2,940** plans. It also checked both objectives against the unpruned 4,761-link formulation on 16 reference allocations. All checks passed. The solver and export took about 15 seconds on the local run.

## Reproduce

### Run from a fresh clone

Run from the repository root. This workflow uses public TLC trip and zone data, public NOAA weather data, and the [2023 reference feature export already in the repository](../section5_validation_handoff/features_v2.zip). Use a fresh output directory for a new experiment. On macOS, fitting XGBoost requires an accessible OpenMP runtime.

```bash
python -m pip install -r requirements-trees.txt
python -m pip install duckdb==1.2.2 pyshp==2.3.1 shapely==2.0.7 pyproj==3.6.1

or_repro=OR_extension/local/reproduction
mkdir -p "$or_repro"
unzip section5_validation_handoff/features_v2.zip -d "$or_repro/reference_2023"

python OR_extension/prepare.py --output "$or_repro/prepared"

python OR_extension/evaluate.py \
  --prepared "$or_repro/prepared" \
  --previous-features "$or_repro/reference_2023/features_v2" \
  --output "$or_repro/evaluation_2024"

python OR_extension/solve.py \
  --input-dir "$or_repro/evaluation_2024" \
  --output "$or_repro/or_results_2024"

python OR_extension/benchmark.py \
  --input-dir "$or_repro/evaluation_2024" \
  --solution-dir "$or_repro/or_results_2024" \
  --output "$or_repro/or_benchmark_2024"

python OR_extension/robustness.py \
  --local "$or_repro" \
  --output "$or_repro/or_robustness_2024"
```

Preparation uses the team notebooks' aggregation and feature logic. It downloads Yellow records from December 2022 through December 2024, builds the zone–hour panel, and reuses verified monthly aggregates if a preparation run is restarted in the same directory. The first month supplies lag history. The repository's 2023 reference export checks the selection-era feature fingerprint before either final model is fitted. Updated source records can change that fingerprint and cause evaluation to stop.

A clean-output run in the pinned environment reproduced the feature Parquet, both 2024 forecasts, the primary OR summaries, and all robustness summary rows exactly. Forecast scores also matched. Training and prediction durations are measured separately on each run.

### Replay with data from a previous run

If an earlier run already produced `evaluation_2024/`, use it as the input to `solve.py` and `benchmark.py`. The primary replay reads `or_inputs.parquet`, `or_zones.csv`, `or_movement_costs.csv`, and `run_config.json`. Compare the newly generated summaries with [the committed summary tables](summary_tables/). The [robustness analysis](robustness_results.md) also needs the prepared panel and features.

The two fitted models are saved locally as UBJ files.

The solver writes its outputs under `local/or_results_2024/`. The local verification record is stored alongside them.

| File | Contents |
| --- | --- |
| `scenario_summary.csv`, `paired_summary.csv` | Four model–penalty averages and paired hourly cost changes |
| `hourly_results.csv`, `hourly_tuned_minus_untuned.csv` | Scores for each allocation and matched hourly differences |
| `allocation_flows.parquet`, `zone_allocations.parquet` | Origin–destination allocations and zone-level pickups, supply, and shortages |
| `example_hour_metrics.csv`, `example_hour_moves.csv` | The selected example, including its ranked movement routes |
| `or_run_config.json`, `verification.json` | Input and solver fingerprints, tolerances, and verification checks |

The benchmark adds `evaluation_summary.csv`, `hourly_no_reposition.csv`, and `diagnostics.json` under `local/or_benchmark_2024/`.
