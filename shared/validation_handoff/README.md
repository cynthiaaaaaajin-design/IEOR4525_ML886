# Sections 2–4 validation files for Section 5

This handoff contains the saved July–November 2023 validation outputs for Yellow Taxi and High-Volume For-Hire Vehicles (FHVHV). All three archives can be downloaded and extracted into the same directory.

| Archive | Contents |
| --- | --- |
| [section2_validation_predictions.zip](section2_validation_predictions.zip) | Historical Mean, OLS, and selected Lasso for both services: 30 prediction Parquets (three models × two services × five folds), baseline/Lasso run configs, fold metrics, and selected alphas. The source run is `validation_20261207_173957`. |
| [validation_predictions.zip](validation_predictions.zip) | Zone–hour prediction Parquet files and fold configurations for tuned XGBoost (Yellow trial 020 and FHVHV trial 021), untuned XGBoost, and untuned Random Forest. Each configuration has five folds per service. Run configurations and summary metrics are included. |
| [features_v2.zip](features_v2.zip) | The matching 2023 export from Notebook 02, containing `features.parquet`, `feature_sets.json`, and `feature_manifest.json`. The three SHA-256 hashes match the XGBoost run configuration. |

For each service and fold, the prediction files contain the same unique `zone` and `hour` keys. They include observed and predicted counts as `actual_count` and `pred_count`. Use `zone` and `hour` to join the matching features for the zone-relative busy-period analysis. The baseline fold configuration paths are relative to the extraction directory.

Random Forest results are untuned and can serve as the interim comparison while tuning is pending. All files in the handoff cover 2023 validation or its inputs.

## Section 2 prediction package

The Section 2 archive extracts to `baselines/` and `lasso/`, alongside the tree archive's `untuned/` and `xgboost_tuning/` folders. Each prediction file includes `zone`, `hour`, `borough`, `actual_count`, `pred_count`, `mase_scale`, `demand_level`, and `busy`. Counts are already back-transformed; the MASE scales and group labels are derived from training data.

`section2_prediction_entries.json` supplies the 30 Section 2 entries to merge into the evaluator's full five-model manifest, with paths relative to the extraction directory. It is not a standalone five-model manifest. `alignment_checks.json` records the completed alignment checks.

The matching 2023 `features_v2.zip` export has identical selection-era input fingerprints to the Section 2 run. Across all ten service/fold pairs, the Section 2 prediction keys and actuals match untuned RF and tuned XGBoost (Yellow trial 020; FHVHV trial 021); training MASE scales agree within floating-point precision, and demand/busy labels agree. The Section 2 source export has a longer overall date extent, so its whole-file hashes and coverage metadata differ from the tree export. Relevant 2023 model inputs were checked using the shared keyed fingerprints.

These are existing saved validation outputs. No model retraining or real 2024 evaluation is needed to use the handoff. For the Section 2 findings and figures, see [the analysis](../section2_results/analysis.md).
