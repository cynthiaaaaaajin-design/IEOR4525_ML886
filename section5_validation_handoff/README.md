# Sections 3–4 validation files for Section 5

This handoff contains the saved July–November 2023 validation outputs for Yellow Taxi and High-Volume For-Hire Vehicles (FHVHV). Both archives can be downloaded and extracted into the same directory.

| Archive | Contents |
| --- | --- |
| [validation_predictions.zip](validation_predictions.zip) | Zone–hour prediction Parquet files and fold configurations for tuned XGBoost (Yellow trial 020 and FHVHV trial 021), untuned XGBoost, and untuned Random Forest. Each configuration has five folds per service. Run configurations and summary metrics are included. |
| [features_v2.zip](features_v2.zip) | The matching 2023 export from Notebook 02, containing `features.parquet`, `feature_sets.json`, and `feature_manifest.json`. The three SHA-256 hashes match the XGBoost run configuration. |

For each service and fold, the prediction files contain the same unique `zone` and `hour` keys. They include observed and predicted counts as `actual_count` and `pred_count`. Use `zone` and `hour` to join the matching features for the zone-relative busy-period analysis. The baseline fold configuration paths are relative to the extraction directory.

Random Forest results are untuned and can serve as the interim comparison while tuning is pending. All files in the handoff cover 2023 validation or its inputs.
