# Section 2: Historical Mean, Linear Regression, and Lasso

Validation run: `validation_20261207_173957`. All results below use the five expanding July–November 2023 validation folds. This document reports 2023 validation only. The group has separately completed the frozen five-model 2024 evaluation, including Historical Mean, OLS and Lasso; see [the final comparison](../section5_results/final_2024/report_draft.md).

## Protocol

| Validation month | Training months (2023) |
|---|---|
| July | January–June |
| August | January–July |
| September | January–August |
| October | January–September |
| November | January–October |

The response is log(1 + hourly pickups). Historical mean averages this log target by zone, weekday and hour, with zone/global fallbacks. Its count forecast is expm1(mean(log1p(pickups))), not the arithmetic mean of pickup counts. OLS and Lasso use the shared 29-predictor base specification: categorical zone/borough/hour/weekday, cyclic month, historical demand, neighbor demand, weather, holidays, drop-offs and completed-trip duration. Count-history predictors use log1p and the signed trend uses a difference of log1p three-hour means. Encoders and scales are fitted within each training fold. Predictions are clipped at zero on the log scale and back-transformed with expm1.

Lasso minimizes squared log-target error divided by twice the training sample size plus alpha times the L1 coefficient norm; the intercept is unpenalized. All encoded predictors are scaled to unit training standard deviation. One alpha per service is selected from 13 values between 1e-6 and 1 by equal-fold mean count-scale MAE.

## Validation results

**Coverage and interpretation.** These are scores on retained hours, not complete-calendar-month estimates. Yellow retains 68.1% of September hours and 62.4% of October hours; both services retain 66.8% of November hours. Models share identical evaluation keys within each service/fold, but nonrandom exclusions limit generalization to excluded hours. Lasso uses these same folds for alpha selection and reporting, so its scores are tuning/validation results, not independent test performance.

Headline metrics are equal-weight means of the five fold metrics. MAE/RMSE are in pickups per zone-hour; MASE divides absolute errors by each zone's training-only seasonal error scale. Zero/missing scales are excluded and coverage is reported in the fold tables.

| Service | Model | MAE | RMSE | MASE | Log RMSE |
|---|---|---:|---:|---:|---:|
| yellow | Historical mean | 3.4715 | 12.6639 | 0.9261 | 0.3330 |
| yellow | OLS | 2.9004 | 10.2412 | 1.1230 | 0.3330 |
| yellow | Lasso | 2.9005 | 10.2421 | 1.1224 | 0.3330 |
| yellow | Seasonal naive | 3.7950 | 13.9199 | 1.0957 | 0.4425 |
| fhvhv | Historical mean | 14.9470 | 31.4315 | 0.8710 | 0.2830 |
| fhvhv | OLS | 12.4725 | 25.2881 | 0.8247 | 0.2538 |
| fhvhv | Lasso | 12.4731 | 25.2911 | 0.8246 | 0.2538 |
| fhvhv | Seasonal naive | 18.0589 | 37.4855 | 1.0633 | 0.3545 |

![Mean validation metrics](figures/02_model_comparison.png)

- **yellow:** OLS reduces count MAE by 16.5% relative to historical mean. Lasso differs from OLS by +0.00018 pickups in mean MAE, offering no material predictive gain at the selected penalty.
- **fhvhv:** OLS reduces count MAE by 16.6% relative to historical mean. Lasso differs from OLS by +0.00065 pickups in mean MAE, offering no material predictive gain at the selected penalty.

Yellow illustrates why rankings depend on the metric: OLS reduces count MAE and RMSE, but its MASE rises from 0.9261 to 1.1230 relative to historical mean. The improvement is therefore metric-dependent. Low-demand zones have small training seasonal-error denominators, so small absolute errors can contribute disproportionately to MASE. Report the demand-level breakdown alongside the headline count metrics. FHVHV improves on both count and scaled-error metrics.

## Regularization and retained features

| Service | Selected alpha | November nonzero / encoded coefficients | November numeric retained / numeric predictors |
|---|---:|---:|---:|
| yellow | 1e-06 | 314/321 | 25/25 |
| fhvhv | 1e-06 | 315/321 | 24/25 |

Both selected penalties lie at the lower grid boundary. They are the best tested penalties under the validation MAE objective, not established global optima. OLS is the unpenalized reference; demonstrating the effect of the penalty does not require Lasso to outperform it. Lasso is nearly unpenalized and retains most coefficients. Stronger penalties yield sparser fits but do not improve the selected MAE objective here. This is a regularization comparison, not evidence that a small definitive feature subset was discovered. Collinear category indicators and correlated histories also limit individual coefficient interpretation.

**The effect of regularization depends on the evaluation metric.** Both services select `alpha=1e-6` by equal-fold mean count MAE. Among the tested penalties, Yellow instead achieves its lowest mean MASE at `alpha=1e-2`: MASE falls from 1.1224 to 0.9653, while MAE rises from 2.9005 to 3.1313 pickups per zone-hour. FHVHV has a smaller tradeoff: its lowest mean MASE occurs at `alpha=1e-3` (0.8185 versus 0.8246 at the selected alpha), while MAE rises from 12.4731 to 12.6209. MASE gives more weight to errors in zones with small training seasonal-error scales, so its ranking can differ from count MAE. We retain MAE as the selection criterion and report the MASE comparison as validation sensitivity analysis; it does not establish an independent test improvement or trigger a different final-test alpha.

![Regularization and sparsity](figures/04_regularization.png)

## Coverage and error breakdowns

All models use identical keyed evaluation rows within each service/fold. The shared mask excludes Yellow's official-source low-coverage interval (21 September 2023 13:00 through 24 September 2023 23:00) and affected histories, plus the common DST/weather exclusions. The FHVHV own-service mask is independent of the Yellow anomaly. These exclusions are not zero filling or imputation.

- yellow, Sep: 68.1% of calendar hours retained (490/720).
- yellow, Oct: 62.4% of calendar hours retained (464/744).
- yellow, Nov: 66.8% of calendar hours retained (481/720).
- fhvhv, Sep: 99.6% of calendar hours retained (717/720).
- fhvhv, Nov: 66.8% of calendar hours retained (481/720).

Group tables pool retained validation rows with the appropriate metric weights; they are not equal-fold averages. The high-volume slice uses actual demand above the training global 95th percentile. It is a retrospective volume slice, not a zone-relative anomaly or causal event analysis. Seasonal MASE uses 168 calendar-hour history, not positional shifts on a filtered panel.

![Group error breakdowns](figures/05_error_breakdowns.png)

## Computation and interpretation limits

Recorded OLS and historical-mean fit times describe one model per fold. Lasso fit time covers all 13 alpha candidates jointly; it must not be compared as single-alpha training cost. Input-frame memory and Gram size are not peak process memory. [Notebook 08](../08_section5_training_experiments.ipynb) provides controlled training-size and cross-service experiments for XGBoost. A [separate single-seed OLS row-count check and Python-allocation profile](supplementary/README.md) support Appendix D.3. These are not a common five-model process-RSS benchmark.

The same folds are used for alpha selection and reporting, and representation choices were revised after validation diagnostics. These are tuning/validation findings, not independent generalization or statistical-significance estimates. Other limitations include nonrandom excluded hours, a single weather station, assumed weather-report availability, correlated predictors, and smooth rather than unrestricted monthly seasonality.

## Reproducibility and final-evaluation handoff

The shared [baseline config](validation/baselines/run_config.json) and [Lasso config](validation/lasso/run_config.json) contain matching input fingerprints. The [selected-alpha file](validation/lasso/selected_alphas.csv) agrees with the alpha mapping stored during selection. All five folds are recorded, and every recorded model uses pre-2024 outcomes only.

The rerun used the same modeling specification and prepared data as the previous saved run. The maximum absolute change across mean MAE, RMSE, MASE and log RMSE was 0; the substantive conclusions are unchanged.

Open notebooks 03–05 for executed tables and figures. From the shared prepared feature files, notebook 05 with RUN_TRAINING=True regenerates the baseline/Lasso runs and report. Keep RUN_FINAL_TEST=False during validation. The [Section 2 prediction archive](../section5_validation_handoff/section2_validation_predictions.zip) contains all 30 validation prediction Parquets and their run configs for the evaluation team. Fitted fold models remain in the local results directories.

For the later group-approved final evaluation, the compact selection directory `section2_results/validation/lasso` can be passed to `evaluate_lasso_2024`, together with the matching prepared inputs and an explicit final-test opt-in. The evaluator freezes these alphas, refits on all eligible January–December 2023 rows, and evaluates 2024. The committed selection artifacts do not require another validation run when the data and specification remain unchanged.

The published configurations freeze selection metadata. Refit requires the matching feature exports; the compact directory contains neither fitted estimators nor all row-level predictions. If selection-era inputs or the specification change, regenerate validation before final evaluation.
