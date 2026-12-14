# Section 5 training-data experiments

Open the [executed notebook](../08_section5_training_experiments.ipynb) to see the comparisons with their figures.

![Overview of all six training-data experiments](figures/section5_experiment_overview.png)

Run these experiments from the project root after installing `requirements-trees.txt`. Use the three matching files from the shared `features_v2` export: `features.parquet`, `feature_sets.json`, and `feature_manifest.json`.

| Experiment | Saved outputs |
|---|---|
| Cross-service features and training history | [Summary](full/summary.csv), [results by fold](full/fold_comparisons.csv), [run settings](full/run_config.json) |
| Cross-service feature ablation | [Summary](ablation/summary.csv), [results by fold](ablation/fold_comparisons.csv), [run settings](ablation/run_config.json) |
| Controlled sample size | [Summary](sample_size/summary.csv), [results by fold and seed](sample_size/fold_comparisons.csv), [run settings](sample_size/run_config.json) |
| Tuned dropoff sensitivity | [Summary](tuned_dropoffs/summary.csv), [results by fold](tuned_dropoffs/fold_comparisons.csv), [run settings](tuned_dropoffs/run_config.json) |
| Matched-row history | [Summary](matched_history/summary.csv), [results by fold and seed](matched_history/fold_comparisons.csv), [run settings](matched_history/run_config.json) |

| Experiment | Comparison | Yellow Taxi MAE | FHVHV MAE |
|---|---|---:|---:|
| Training history | Recent 1 month → all available months | 3.0165 → 2.5194 | 12.9913 → 11.1701 |
| Cross-service history | Own service → all other-service features added | 2.5194 → 2.5005 | 11.1701 → 11.1863 |
| Dropoff ablation | Own service → other-service dropoffs alone added | 2.5194 → 2.4960 | 11.1701 → 11.2600 |
| Controlled sample size | 25% → 75% → 100% of fitting rows within the same time span | 2.5896 → 2.5017 → 2.5194 | 11.4784 → 11.2194 → 11.1701 |
| Tuned XGBoost | Own service → ride-hailing dropoffs alone added | 2.3819 → 2.3666 | — |
| Matched-row history | Recent three months → equally many rows spread over all eligible months | 2.6836 → 2.5695 | 11.7428 → 11.3482 |

```sh
python section5_training_experiments.py --service yellow --split val_2023_07 \
  --output-dir results/section5_training/smoke
python section5_training_experiments.py --output-dir results/section5_training/full
```

The experiments use the five expanding 2023 validation folds. The baseline experiments cover Yellow Taxi and FHVHV. The tuned sensitivity check focuses on Yellow Taxi. The 2024 holdout stays outside these experiments.

| Question | Paired comparison |
|---|---|
| Does the other service's history improve forecasts? | Compare `both_full` with `own_full`. The added predictors describe the other service's past activity. Each model still predicts pickups for one service. Both fits use the same training rows and validation rows. |
| How does more training history affect accuracy and cost? | Compare `own_recent_1m`, `own_recent_3m`, and `own_full` using the same own-service predictors. The windows end at the same cutoff. This measures the effect of adding older observations, which changes both the amount and age of the training data. |

Use `summary.csv` for a table of equally weighted fold averages and `fold_comparisons.csv` to see whether the same pattern holds month by month. A negative MAE delta means improvement over `own_full`. Fit time excludes feature loading and encoding. The CSV also reports encoding and prediction times separately. All variants within a fold share the same training-only seasonal MASE scale.

The model rankings and breakdowns by borough, hour of day, and demand level are Yuetong's half. Those can use the existing model metrics and saved zone-hour predictions independently of these experiments.

## 2023 validation figures

![Monthly MAE changes from adding the other service's history](figures/cross_service_effect.png)

![MAE improvement and fitting time for different training windows](figures/training_history_tradeoff.png)

## Cross-service feature ablation

```sh
python section5_training_experiments.py --ablation --output-dir results/section5_training/ablation
```

For each target service, the experiment keeps its own features and splits the 16 predictors from the other service into three groups:

- **Pickup demand** includes local and nearby-zone pickup history.
- **Dropoffs** includes the last hour and the recent three-hour count.
- **Trip duration** includes recent completed trips in the zone and citywide.

Compare each `add_*` variant with `own_full` to measure the group's contribution on its own. Compare each `drop_*` variant with `both_full` to measure what changes when that group is removed from the full model. A positive MAE change after dropping a group means that removing it increased the error. Each comparison uses the same training rows, validation rows, seasonal MASE scale, and XGBoost settings within its fold. Average the five validation folds equally and check signs across months when effects are small.

**Yellow taxi.** Adding only ride-hailing dropoff counts reduced mean MAE from 2.5194 to 2.4960 (0.93%), with lower MAE in all five folds. Removing those counts from the full cross-service model increased mean MAE from 2.5005 to 2.5289, also in all five folds. Adding pickup history or trip-duration features alone changed mean MAE by less than 0.002 pickups.

**Ride-hailing.** Adding any single Yellow Taxi feature group increased mean MAE relative to using ride-hailing history alone. Trip duration had the smallest increase, from 11.1701 to 11.1772, with improvements in three of five folds. These comparisons are descriptive results from the 2023 validation windows.

## Controlled sample size and tuned sensitivity

```sh
python section5_training_experiments.py --sample-size --output-dir results/section5_training/sample_size
python section5_training_experiments.py --tuned-dropoffs --output-dir results/section5_training/tuned_dropoffs
python section5_memory_benchmark.py --output results/section5_training/peak_fit_memory.csv
```

The sample-size experiment keeps each fold's eligible date range and own-service feature list fixed. It fits on 25%, 50%, 75%, or 100% of eligible training rows. The partial samples use seeds 42, 123, and 2026 and are nested within each seed, with sampling stratified by calendar month and hour of day. Features still have access to the original lag history. Each fold's validation rows and seasonal MASE scale are shared. MAE and timing average seeds within each fold before averaging the five folds equally.

The supplementary [memory measurements](sample_size/peak_fit_memory.csv) replay the two services and four row shares in all five folds (40 fits), using seed 42 for partial samples. Each XGBoost 2.1.4 fit runs in a fresh process on macOS ARM64. Peak RSS is the peak resident set size of that process through the end of fitting. It includes the Python runtime, loading the already encoded input, and the estimator, and excludes feature preparation in the parent process. The table reports the mean of the five per-fold peaks in MiB.

| Fitting rows | Taxi MAE | Taxi fit (s) | Taxi predict (s) | Taxi peak RSS (MiB) | FHVHV MAE | FHVHV fit (s) | FHVHV predict (s) | FHVHV peak RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% | 2.5896 | 0.78 | 0.102 | 301 | 11.4784 | 1.05 | 0.135 | 304 |
| 50% | 2.5349 | 1.62 | 0.100 | 403 | 11.3106 | 2.27 | 0.133 | 407 |
| 75% | **2.5017** | 2.45 | 0.100 | 505 | 11.2194 | 3.51 | 0.134 | 512 |
| 100% | 2.5194 | 3.22 | 0.099 | 616 | **11.1701** | 4.60 | 0.135 | 622 |

At 75%, Yellow Taxi mean MAE was 0.70% lower than the full-sample fit, with improvements in three of five folds. For FHVHV, the full sample had the best MAE in all five folds versus 75%, although the average gap was 0.44% relative to the full sample. Fitting on 75% of the rows took about 24% less time and used about 18% less peak RSS for either service. Prediction time for an entire validation fold remained close to 0.10 seconds for Yellow Taxi and 0.13–0.14 seconds for FHVHV. Timing excludes feature loading and encoding. These results are specific to the tested model, machine, and validation folds.

![Forecast error and fit time at each share of training rows](figures/sample_size_control.png)

The tuned check reuses the team's MAE-selected Yellow Taxi candidate (trial 020) and its recorded boosting rounds for each fold. It holds those settings fixed across the own-service, all-cross-service, add-dropoffs, and remove-dropoffs variants. It uses the same validation months that informed the original tuning, so the results describe sensitivity to the model settings on these folds. Fit times cover estimator fitting on the local machine.

| Yellow Taxi model | Own service MAE | All cross-service features MAE | Add only ride-hailing dropoffs MAE | All except ride-hailing dropoffs MAE |
|---|---:|---:|---:|---:|
| Baseline XGBoost | 2.5194 | 2.5005 | **2.4960** | 2.5289 |
| Tuned XGBoost, trial 020 | 2.3819 | 2.3729 | **2.3666** | 2.3801 |

Adding only the ride-hailing dropoff features improved Yellow Taxi MAE in all five validation months under both model settings. The mean reduction was 0.93% with the baseline settings and 0.64% with the tuned settings. Removing dropoffs from the full tuned feature set increased MAE in four of five months. The tuned own-service control reproduced the team's published MAE, RMSE, and MASE for each fold.

![Feature-group ablation and monthly Yellow Taxi dropoff effects under both model settings](figures/dropoff_ablation_and_tuning.png)

## What the comparisons establish

The longer-window experiment asks whether adding older months helps in practice. Because it changes both the date range and the row count, the sample-size experiment keeps the range fixed and varies the number of fitting rows. Together, they show that adding months improved both services, while the last 25% of rows within an already broad window gave only a small gain for FHVHV and a small loss for Yellow Taxi at the tested settings.

The full cross-service comparison showed a modest and asymmetric effect. The add-one and leave-one-out tests identify ride-hailing dropoffs as the most consistent Yellow Taxi signal in these folds. The tuned check tests whether that direction survives a change in model specification on the same validation months.

## Matched-row history experiment

```sh
python section5_training_experiments.py --matched-history --output-dir results/section5_training/matched_history
```

Compare all eligible rows from the most recent three months with equal-sized samples drawn from the full available history, including recent months. For each validation fold, the broad sample matches the recent window's exact fitting-row count and hour-of-day distribution. Within each hour, sample from eligible months in proportion to their row counts using seeds 42, 123, and 2026. The predictors, XGBoost settings, validation rows, and MASE scale stay fixed. Lagged features retain their original observed history. This comparison tests the effect of spreading a fixed fitting-row budget over a broader time window.

| Target | Recent three months MAE | Equal-sized broader sample MAE | Change | Months improved |
|---|---:|---:|---:|---:|
| Yellow Taxi | 2.6836 | 2.5695 | −4.25% | 4 of 5 |
| Ride-hailing | 11.7428 | 11.3482 | −3.36% | 3 of 5 |

The broader samples helped both services most from September through November. In August, the recent window was better for both services. This pattern supports broader coverage at the tested row budget while leaving the cause of the monthly differences open.

![Monthly MAE changes for equally sized recent and broader samples](figures/matched_history.png)

![Leave-one-group-out effects for cross-service features](figures/dropoff_removal.png)
