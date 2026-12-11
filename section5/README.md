# Section 5A: Model comparison and error analysis

This is Yuetong's evaluation work. Xin's cross-service, training-size and compute-cost experiments remain separate. Start with the executed [notebook 08](../08_section5_model_comparison.ipynb). All conclusions concern July–November **2023 validation**, not the held-out 2024 test.

## What is available now

- A five-model comparison for Yellow and FHVHV, equal-weighted across the five expanding validation months.
- Explicit model versions: Historical Mean, OLS, selected Lasso, untuned Random Forest, and the existing MAE-leading tuned XGBoost candidates (Yellow trial 20; FHVHV trial 21).
- A separate XGBoost variant table retaining the untuned model and Yellow trial 2, which has the best shortlisted Yellow MASE. The chosen primary version is not a claim that one candidate wins every metric.
- Borough, hour, training-zone demand-level and high-volume errors for the **three Section 2 models only**, using their committed summaries.
- Input-policy, split, row-count, training-boundary, feature-set and MASE-coverage checks. Baseline/Lasso selection fingerprints agree. **Matching counts do not prove that all five models used identical zone/hour keys.** The tree-model input export has a different overall date extent; raw file hashes cannot establish selection-era equivalence across the two exports.
- A tested importer that independently aligns the five models' predictions and calculates pooled error breakdowns, over/underprediction, the Manhattan evening-rush slice, and a fixed forecast illustration once prediction files arrive.

## Reproduce the committed report

From the repository root, use a separate environment:

```bash
python3 -m venv .venv-section5
source .venv-section5/bin/activate
python -m pip install -r requirements-section5.txt
python section5_evaluation.py --output-dir results/section5/reproduction_01
python -m unittest discover -s tests -p 'test_section5.py' -v
```

The CLI requires a new output directory and publishes it only after successful completion. It does not fit models or download trip data. The notebook defaults to reading `section5_results/`, so it can be run from a fresh clone with analysis dependencies. Set `REBUILD_PUBLISHED=True` to regenerate into a new local run directory. No prepared features are required for the published-summary route.

## How to read the metrics

| Quantity | Definition |
|---|---|
| MAE | Mean absolute count error; primary descriptive ranking |
| RMSE | Square root of mean squared count error; more sensitive to large errors |
| MASE | Absolute count error divided by the zone's training-only 168-calendar-hour seasonal scale; exclude nonpositive/missing scales and report coverage |
| Bias | Mean(predicted − actual); positive means overprediction. Requires row-level predictions |
| Underprediction rate | Fraction of rows with predicted < actual; exact ties are neither over- nor underprediction |
| Headline aggregation | Arithmetic mean of the five monthly metrics; fold SD is descriptive variability, not a standard error or confidence interval |
| Group aggregation | Pool retained rows; weight MAE by n, RMSE squared by n, and MASE by valid-scale n before final transformations |

Yellow and FHVHV are separate tasks with different demand scales. Do not interpret their absolute MAEs as comparable task difficulty. Hyperparameters and representation choices used these validation folds; this report is not an independent test or significance analysis.

## Group definitions

- **Borough:** shared TLC lookup, retaining EWR as its own category.
- **Hour:** New York local clock, 0–23. Missing/excluded hours are not filled.
- **Day type:** Monday–Friday versus Saturday–Sunday; weekday is not a holiday-excluded working-day definition.
- **Demand level:** terciles of zone means computed within each training fold, inherited from `training_statistics`. This describes normally low/medium/high-demand zones, not low/medium/high realized demand in an individual hour. Unseen zones remain explicit.
- **High volume (`busy`):** actual demand above the service-wide training 95th percentile. This can be dominated by usually busy zones; it is not a local anomaly flag.
- **Manhattan evening rush:** borough Manhattan, Monday–Friday, hours 16–19 inclusive (16:00–19:59). Evaluate the intersection directly; separate borough and hour summaries cannot answer this question.
- **Optional zone-relative busy:** actual demand above that zone's training 95th percentile, using matching prepared features. Missing or nonpositive thresholds are labeled `ineligible`, not silently treated as ordinary hours. Thresholds and eligibility are exported. A location-specific threshold still does not adjust for weekday/hour or establish an external event cause.
- **Forecast illustration:** zone 161, July 10–16, 2023, fixed before examining row-level residuals. This is an illustration, not an automatically chosen busy-period example. Plotting reindexes the hourly grid so lines do not bridge missing observations.

## Prediction handoff: needed to finish all-five-model error analysis

Ask each owner for the five validation-fold prediction files and the corresponding run configuration. Baseline, Lasso, untuned trees, and tuned XGBoost already export the required schema. Request **Yellow trial 20 and FHVHV trial 21**, not an unlabeled XGBoost export. Confirm training versions with the owners; the importer checks declared model versions and saves file hashes but cannot infer how an estimator was trained from predictions alone.

Required columns in each CSV or Parquet:

```text
zone, hour, borough, actual_count, pred_count, mase_scale, demand_level, busy
```

Use count-scale predictions, not log predictions. Preserve the training-derived MASE scales and group labels. Do not reconstruct these from validation outcomes. Extra export columns such as `pred_log`, `actual_log`, and `hour_of_day` are accepted but not required.

Copy [prediction_manifest.example.json](prediction_manifest.example.json) to a local file under `results/`, then replace the example paths with actual shared files. Paths resolve relative to the manifest. It contains all 50 required entries (two services × five months × five models). To evaluate one service, remove the other service from both `services` and `predictions`; all five months and models are still required. The template contains no real predictions.

```bash
python section5_evaluation.py \
  --prediction-manifest results/section5_inputs/prediction_manifest.json \
  --output-dir results/section5/aligned_01
```

By default the importer rejects mismatched key sets. Investigate differences first. If a common-subset comparison is intentional, pass `--allow-intersection`; the original, retained and dropped counts for every model/fold are exported in `alignment_coverage.csv`. It rejects duplicate keys, nonfinite or negative counts, conflicting actuals, incompatible MASE scales/group labels, wrong-month rows and any 2024 outcomes. It processes one service/fold at a time.

For zone-relative busy-period analysis, add `--feature-dir features_v2`. This uses the shared loader and quality mask, restricts inputs to pre-December 2023, estimates thresholds on January up to each validation month, and checks that the feature outcomes match the evaluated keys. The full feature files and their hashes are needed only for this optional route.

Key outputs after prediction handoff:

| File | Purpose |
|---|---|
| `aligned_fold_metrics.csv`, `aligned_equal_fold.csv` | Recomputed five-model overall comparison |
| `aligned_group_folds.csv`, `aligned_group_pooled.csv` | Borough/hour/day type/demand/busy errors, sample counts, mean actual, bias and underprediction rate |
| `manhattan_evening_pooled.csv`, `manhattan_evening.png` | Direct answer to the Manhattan evening-rush question |
| `alignment_coverage.csv` | Exact sample-alignment audit, including exclusions |
| `prediction_vs_published.csv` | Differences from published metrics/counts; investigate changes rather than overwrite the published results |
| `prediction_sources.json`, `run_config.json` | Input hashes, versions, aggregation and scope |
| `fixed_forecast_example.csv`, `fixed_forecast_example.png` | Actual-versus-predicted illustration, if the fixed window is available |
| `zone_busy_thresholds.csv` | Optional training-only local thresholds and eligibility |

`aligned_group_pooled.csv` includes a `folds` column; group coverage may vary. Missing groups are not zero-error groups. Group sample sizes and average actual demand should accompany absolute-error comparisons.

## Current conclusions and remaining work

The published overall scores favor tuned XGBoost for both services. Linear-model summaries already show that an overall improvement does not imply improvement in every area or demand group. The executed notebook develops these findings with exact tables and figures.

Five-model group rankings, signed bias, and the Manhattan evening-rush answer remain **pending shared predictions**. Zone-relative busy analysis additionally needs matching prepared features. No such missing empirical result is synthesized here. The optional notebook cells run the completed importer once these files are supplied. Freeze the group protocol before the separate final 2024 evaluation.
