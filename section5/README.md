# Section 5A: Five-model comparison and error analysis

Yuetong's contribution: model comparisons and errors by place, time, demand level and busy periods. Xin's cross-service and training-data experiments are separate. Read [the executed comparison notebook](../08_section5_model_comparison.ipynb).

## Completed evidence

- `section5_results/evaluation_validation/`: independently keyed July–November **2023 validation** analysis of five models and both services. Uses shared HM/OLS/Lasso/XGBoost predictions and a replay of the frozen tuned RF. Includes overall and monthly metrics, alignment coverage, borough/hour/day-type/demand-tier/high-volume/local-busy breakdowns, signed bias, Manhattan weekday evening rush, and actual/predicted curves.
- `section5_results/evaluation_final_2024/`: separate **2024 holdout summary** from the final evaluation already committed by the group. Audits all 10 model/service results and reconstructs annual MAE/RMSE/MASE from each group dimension. It does not refit or retune models. Upstream final predictions are not in the shared archives, so row identity relies on the group's final runner and verification. Signed final bias and the Manhattan final intersection cannot be recovered from these marginal summaries.
- Root-level `published_*` files retain the source-summary comparison with the tuned RF snapshot. The validation replay reconciliation table discloses differences instead of silently replacing original published results.

## Reproduce

Use a separate virtual environment with `requirements-section5.txt` from the repository root. No XGBoost installation is required to analyze saved predictions or final summaries. The tuned RF replay uses scikit-learn. RF results can vary across library versions; the replay saves its version and input fingerprint, and the analysis exports differences versus published metrics. Use the original tree-model environment for exact version matching where possible.

```bash
python prepare_section5_predictions.py --replay-rf
python section5_evaluation.py \
  --prediction-manifest results/section5_inputs/complete_manifest.json \
  --feature-dir results/section5_inputs/features_v2 \
  --output-dir results/section5/reproduction_validation
python section5_final_summary.py --output-dir results/section5/reproduction_final
python -m unittest discover -s tests -v
```

The first command extracts the three committed archives and replays the 10 tuned RF folds with frozen settings; it may take several minutes. It does no hyperparameter search. Use new output paths for another run (`--rf-root`, `--manifest` and `--output-dir`). To reuse the replay already on this machine, omit `--replay-rf`. Large feature/prediction files stay under ignored `results/`; compact tables, audit hashes and figures are committed. The notebook reads the committed compact outputs without training or extraction.

## Model and sample contract

The five model labels are HM, OLS, Lasso, **tuned RF**, and tuned XGBoost. RF uses the published per-service settings (100 trees, max_features 0.2, minimum leaves 5/3). XGBoost uses Yellow trial 020 and FHVHV trial 021. Existing final fits use the median validation stopping rounds (385/499). Version selection is frozen from 2023; the test summary does not select models using 2024 scores.

CSV/Parquet prediction schema:

```text
zone, hour, borough, actual_count, pred_count, mase_scale, demand_level, busy
```

Counts are already back-transformed. Scales and grouping labels come from training data. The importer rejects duplicates, wrong-fold or 2024 inputs, unequal key sets by default, conflicting actuals/scales/labels, and nonfinite counts. `--allow-intersection` explicitly permits a common subset and writes original/retained/dropped counts; it does not hide conflicting truth on overlapping keys. Baseline/Lasso and feature-export fingerprints are selection-era equivalent despite different full-file date extents.

## Metrics and groups

- Validation headlines: equal-weight means of five monthly scores. Final annual headlines: pooled 2024 rows. These are displayed separately. Validation fold SD is descriptive, not a confidence interval.
- MAE/RMSE: pickups per zone-hour. MASE: absolute error / training-only zone weekly-seasonal scale; nonpositive/missing scales are excluded with coverage reported. Pooled RMSE is reconstructed from weighted squared RMSE, not directly averaged.
- Bias = mean(predicted − actual); positive means overprediction. Underprediction rate is the fraction with predicted < actual; ties are neither high nor low.
- Borough includes EWR separately. Hour uses the shared naive New York local clock. Day type means Mon–Fri versus weekend, not holiday-excluded business days.
- Demand level: training-zone mean demand terciles, not instantaneous demand bins. Global `busy`: actual demand exceeds the service-wide training q95. Local busy: actual exceeds zone training q95; unseen/nonpositive thresholds are ineligible. Thresholds are estimated only on pre-validation months, exported, and never adjusted using residuals.
- Manhattan case: weekdays, hours 16–19 (16:00–19:59). OR uses hours 17–19; these scopes are explicitly different.
- Fixed illustration: zone 161, July 10–16, 2023. Selected independently of residuals, not presented as an externally verified busy event. Missing hours remain gaps.

## Read the outputs

| File | Meaning |
|---|---|
| `aligned_equal_fold.csv`, `aligned_fold_metrics.csv` | Recomputed validation comparison |
| `alignment_coverage.csv` | Per-model/fold exact-key retention |
| `aligned_group_pooled.csv`, `aligned_group_folds.csv` | All group errors, n, mean actual, signed bias and underprediction rate |
| `manhattan_evening_pooled.csv` | Direct borough × weekday × hour intersection |
| `zone_busy_thresholds.csv` | Training-only per-zone thresholds and eligibility |
| `prediction_vs_published.csv` | Replay/input reconciliation, including library-dependent RF differences |
| `prediction_sources.json`, `run_config.json` | File hashes, declared versions, scope and provenance |
| `evaluation_final_2024/audit.json` | Final-summary checks and limits of upstream evidence |

The validation curves and final scores support model comparison, not causal claims or statistical significance. Nonrandom source/DST/weather exclusions limit coverage. Yellow and FHVHV absolute MAEs have different scales. Final signed residuals or a final Manhattan case would require the two wide `*_predictions_2024.parquet` files from the final evaluator; the summary route explicitly records that limitation.
