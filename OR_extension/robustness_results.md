# OR robustness checks

The original Manhattan weekday evening comparison is the primary experiment. This follow-up uses the same frozen 2024 Yellow Taxi forecasts. Its [protocol](robustness_protocol.json) was recorded before the new allocations were solved, after the primary result was known. The run covers **40 scenarios**, **31,168 paired hour-by-scenario comparisons**, and **62,336 allocations**. An hour can contribute to several scenarios.

**Average realized cost fell in all 40 scenarios.** Outside the primary Manhattan rush window, improvements were generally modest. Some individual hours favored the untuned forecast. Higher supply made the Manhattan rush result more favorable to the tuned forecast under the tested assumptions.

All changes below are **tuned minus untuned**. Negative cost changes favor the tuned forecast. Percentage cost changes divide the sum of matched hourly differences by the untuned cost over the same hours. Movement costs, starting supply, and per-vehicle capacity are held fixed within each model pair. Observed pickups score the allocations after optimization.

## Manhattan across the day

This uses all **8,234** eligible 2024 hours, including weekends. The 550 hours without valid forecasts stay outside the comparison. Each listed time block covers all eligible days of its type.

| Days | Local hours | Retained hours | Cost change, penalty 2 | Cost change, penalty 5 |
| --- | --- | --- | --- | --- |
| Weekday | 00:00–06:00 | 1,470 | -0.42% | -0.55% |
| Weekday | 06:00–10:00 | 979 | -0.66% | -1.35% |
| Weekday | 10:00–17:00 | 1,693 | -0.84% | -0.97% |
| Weekday | 17:00–20:00 | 735 | -0.50% | -0.59% |
| Weekday | 20:00–24:00 | 989 | -0.29% | -0.49% |
| Weekend | 00:00–06:00 | 583 | -0.31% | -0.60% |
| Weekend | 06:00–10:00 | 397 | -0.37% | -0.53% |
| Weekend | 10:00–17:00 | 698 | -0.54% | -0.65% |
| Weekend | 17:00–20:00 | 295 | -0.50% | -0.59% |
| Weekend | 20:00–24:00 | 395 | -0.34% | -0.49% |
| All weekday hours | 00:00–24:00 | 5,866 | -0.54% | -0.78% |
| All weekend hours | 00:00–24:00 | 2,368 | -0.42% | -0.59% |
| All hours | 00:00–24:00 | 8,234 | -0.50% | -0.72% |

The all-hour forecast MAE fell **4.44%**, while realized cost fell **0.51%** at penalty 2 and **0.72%** at penalty 5. At those penalties the tuned plan cost less in **5,133** and **5,219** hours, respectively. Weekday mornings at penalty 5 had the largest cost reduction among the Manhattan time blocks.

## Matched weekday evening geography

Each row uses the same **735** evening hours. Individual boroughs have their own closed fleets. The joint run allows cross-borough moves across **262** TLC zones and excludes EWR. Forecasts are still those from the shared model.

| Network | Zones | Forecast MAE change | Cost change, penalty 2 | Cost change, penalty 5 | Cost units/hour, penalty 2 | Cost units/hour, penalty 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Manhattan | 69 | -4.75% | -0.50% | -0.59% | -13.69 | -36.78 |
| Bronx | 43 | +0.33% | -0.20% | -0.22% | -0.04 | -0.10 |
| Brooklyn | 61 | +0.74% | -0.09% | -0.05% | -0.08 | -0.11 |
| Queens | 69 | -2.85% | -0.02% | -0.03% | -0.13 | -0.42 |
| Staten Island | 20 | -21.27% | -1.75% | -8.78% | -0.01 | -0.08 |
| NYC five boroughs | 262 | -4.26% | -0.36% | -0.52% | -13.00 | -42.86 |

The joint network showed a small cost reduction like Manhattan. Brooklyn and the Bronx had **higher forecast MAE** with trial 020, even though their average allocation cost fell slightly. In the Bronx, the cost reduction came with a small increase in observed shortage and less modeled movement. The weekly bootstrap intervals included zero for **Brooklyn at penalty 5** and **Queens at both penalties**. Staten Island's larger percentage reduction corresponds to about **0.08 cost units per hour** at penalty 5, on a small baseline of about 0.92.

## Alternative penalties and fleet sizes

The following uses the same Manhattan weekday evening hours. The fleet multipliers apply to the same starting distribution for both forecasts. Each placed vehicle still contributes one pickup opportunity per hour.

| Shortage penalty | 80% fleet | 100% fleet | 120% fleet |
| --- | --- | --- | --- |
| 1 | -0.10% | -0.30% | -0.61% |
| 2 | -0.17% | -0.50% | -1.01% |
| 5 | -0.18% | -0.59% | -2.06% |
| 10 | -0.19% | -0.73% | -2.81% |

At 80% of the assumed fleet, the cost reductions were between **0.10% and 0.19%**. At 120%, they were between **0.61% and 2.81%**. The absolute saving also rose with the fleet multiplier at each tested penalty. These comparisons describe sensitivity to assumed supply and costs. Actual idle fleet sizes and road travel times were unavailable, so these are simulated operating costs.

## Verification and files

The primary Manhattan costs matched the original run. An independent check reconstructed all hourly costs from distance and realized shortage, recalculated all 46 summary rows (40 scenarios and 6 pooled views), and verified paired keys and study coverage. The solver checked constraints and the objective for each allocation.

The weekly intervals in `summary.csv` use 2,000 paired resamples of Monday-start calendar weeks and describe variation within this 2024 holdout. They are unadjusted across comparisons.

- `local/or_robustness_2024/summary.csv` contains all scenario and pooled summaries, including intervals and hourly win counts.
- `local/or_robustness_2024/paired_hourly_results.parquet` contains the two forecasts' MAE and realized outcomes for each matched hour.
- `local/or_robustness_2024/verification.json` and `inputs.json` record the validation checks and input fingerprints. Per-scenario Parquet checkpoints support resuming with the same inputs.

From the repository root:

```bash
python OR_extension/robustness.py \
  --local OR_extension/local \
  --output OR_extension/local/or_robustness_2024
```
