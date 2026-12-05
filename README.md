# NYC Taxi Demand Forecasting

Predict next-hour pickups by NYC taxi zone using historical demand, calendar, nearby-zone demand, weather, recent drop-offs, and completed-trip duration. Compare each service's own history with information from both yellow taxis and high-volume ride-hailing vehicles.

Project models: historical mean, linear regression, Lasso, random forest, and XGBoost. Use expanding time validation in 2023 and a separate 2024 test. Report MAE, RMSE, seasonal MASE, and errors by borough, hour, and demand level. Vehicle repositioning is optional.

**Section 2 report:** open **05_section2_report.ipynb** for the consolidated, executed analysis of historical mean, OLS, and Lasso. It contains methods, quality/coverage disclosures, six figure panels, metric interpretation, high-volume errors, timing, and a group handoff checklist. All notebook text, runtime messages, report analysis and figures are in English. The report also explains feature/window choices and one-hot encoding, audits Lasso retention across folds, and includes an assignment-alignment checklist and a short English presentation script. Month is a disclosed feature-specification deviation; later-period testing and the remaining group experiments are marked pending. Set `RUN_TRAINING=True` to rebuild experiments from prepared features; the default reads the saved revised runs. Exported tables and PNG/SVG figures go to `results/section2_report/<run>/`. The notebook embeds its executed outputs, so it can be read without rerunning; rerunning still requires the repository helpers and saved runs or prepared features.

## Minimal reproduction

### A. Read the report without rerunning anything

Open **05_section2_report.ipynb** on this branch. Its saved outputs include the analysis, tables, and six figures. No data download or local installation is needed to read it.

### B. Reproduce Section 2 from the shared prepared features (recommended)

1. Get this branch and install the modeling dependencies. Python 3.12 was used for the recorded experiments:

   ```bash
   git clone --branch cynthia/section2-models https://github.com/cynthiaaaaaajin-design/IEOR4525_ML886.git
   cd IEOR4525_ML886
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements-baselines.txt
   ```

   If the repository is already cloned, switch to `cynthia/section2-models` and pull its latest changes instead of cloning again.

2. Obtain the following **three matching files from the updated notebook 02**, and place them here:

   ```text
   features_v2/
     features.parquet
     feature_sets.json
     feature_manifest.json
   ```

   Use the current shared-policy export: the Parquet must contain the four validity flags, and the JSON predictor lists must omit month. Do not mix files from different exports. No raw trip files or saved model-result directories are needed for this route.

3. Open **05_section2_report.ipynb** in VS Code or Jupyter, select the `.venv` Python kernel, set **`RUN_TRAINING = True`** in its configuration cell, and run all cells from top to bottom. This runs Historical Mean, OLS, seasonal naive, and Lasso for both services on all five 2023 validation folds, then creates the report tables and figures. **Do not run notebooks 03 and 04 first; notebook 05 already calls both training pipelines.**

A fresh clone does not include generated `results/`. Keeping `RUN_TRAINING=False` only works if the saved run directories named in the notebook are already present. The executed notebook can always be read without rerunning.

New outputs are written to:

```text
results/baselines/report_<timestamp>/       # predictions, metrics, and provenance
results/lasso/report_<timestamp>/           # alpha selection and Lasso outputs
results/section2_report/report_<timestamp>/ # tables and six PNG/SVG figures
```

Expected equal-fold validation MAE, approximately:

| Service | Historical mean | OLS | Lasso |
|---|---:|---:|---:|
| Yellow | 3.47 | 2.89 | 2.89 |
| FHVHV | 14.95 | 12.47 | 12.47 |

The 2024 model test remains disabled throughout this route. Package versions and source manifests are recorded in each generated run configuration.

### C. Rebuild the prepared features when they are not shared

- If `nyc_taxi_data_v2/` is already available from notebook 01, install the preparation dependencies listed below, run **02_feature_engineering.ipynb**, then follow route B from step 3.
- Otherwise, install both the preparation and modeling dependencies, run **01_data_preparation.ipynb**, then **02_feature_engineering.ipynb**, then follow route B from step 3. This downloads about 13 GB of trip data; it is unnecessary when the three prepared feature files are available.

For a quick code check without downloading any trip data, run `python -m unittest discover -s tests -v` after installing the modeling dependencies.

## Detailed usage

Clone the repository and work from its folder. Install the dependencies once:

```bash
python -m pip install "numpy<3" "pandas>=2.2,<3" pyarrow duckdb shapely pyproj pyshp
```

1. Run all cells in **01_data_preparation.ipynb**. It downloads TLC trips for 2023–2024 plus December 2022 warmup, prepares hourly zone aggregates, and obtains NOAA weather, holidays, and zone neighbors. Outputs go to `nyc_taxi_data_v2/`. The default includes yellow, green, and FHVHV trips; green is optional. Full trip downloads total about 13 GB, processed one month at a time. Raw trip files are deleted after successful aggregation unless `KEEP_RAW_FILES=True`.
2. Run all cells in **02_feature_engineering.ipynb**. It builds lagged, rolling, neighbor, weather, drop-off, and completed-trip duration features. Outputs go to `features_v2/`: `features.parquet`, `feature_sets.json`, and `feature_manifest.json`. The shared feature lists omit month. The Parquet includes per-feature-set quality flags; all model owners must use the relevant flag before training/evaluation. See the contract below and the notebook's RF/XGBoost example.
3. Install `python -m pip install -r requirements-baselines.txt`, then run **03_baselines.ipynb** for historical mean and ordinary linear regression. It displays the saved run for yellow and FHVHV by default; set `RUN_TRAINING=True` to create a new run. It uses five expanding 2023 validation folds and keeps the 2024 final test disabled until explicitly enabled. See the notebook for the target, baseline, and MASE definitions. The implementation is in `baseline_models.py`; no fitting or downloads happen on import.
4. Run **04_lasso_and_section2.ipynb** for Lasso regularization analysis and the Section 2 comparison. Its default displays the saved real-data run; set `RUN_TRAINING=True` to create a new run. `lasso_models.py` evaluates thirteen alpha values on the same five 2023 folds, scales every encoded column within training, and selects one alpha per service by mean validation MAE. Selected-alpha validation metrics are tuning scores, not independent test results; 2024 remains untouched. The notebook exports regularization and coefficient-path figures plus a short report draft.

### Baseline inputs and outputs

Pulling this repository does **not** pull the prepared dataset. Ask the data owner to share all three files from the same `features_v2/` run, or generate them with notebooks 01 and 02. Generated prediction/data files are not tracked; executed notebooks embed summary results and figures. Notebook execution counters alone cannot establish whether the upstream pipeline has completed elsewhere.

Baseline outputs go to a new timestamped directory under `results/baselines/` (ignored by Git). They include fold metrics, error breakdowns, per-zone/hour predictions, coefficients, and a run configuration. Existing result directories are never overwritten. Validation runs filter out 2024 before reading target outcomes. The CLI provides the same defaults:

```bash
python baseline_models.py --services yellow --output-dir results/baselines/yellow_validation_01
```

Use a new output directory for each run. Only after fixing the modeling protocol, pass `--include-final-test` to also evaluate 2024. The historical mean estimates mean **log1p demand** per zone/weekday/hour; its back-transformed value is not the arithmetic count mean. Seasonal-naive predictions use observed counts from the same zone 168 calendar hours earlier. MASE uses each zone's training-only seasonal error scale; zero or missing scales are excluded and coverage is reported. Input-frame memory is recorded, not peak process memory. Training-data-size curves and the other models remain separate work.

Synthetic checks (no trip downloads):

```bash
python -m unittest discover -s tests -v
```

### Revised Section 2 input policy

`model_input_policy.py` defines the common input policy. Notebook 01 and the base feature calculations in 02 remain unchanged. Notebook 02's model-input export now adds four validity flags and removes month from the shared default predictor lists; existing numeric feature columns and rows are preserved:

- Linear regression and Lasso apply `log1p` to nonnegative demand-count predictors. Signed `trend3` becomes `log1p(recent three-hour mean) - log1p(previous three-hour mean)`. Weather and duration stay on their existing scales. Transformations are deterministic; scaling still fits within each training fold.
- `month` is excluded from the shared default predictor lists for all model families. Its raw column is retained for analysis. This keeps the default inputs aligned and avoids unseen-month aliasing in the linear models.
- Yellow's documented source-coverage anomaly, **2023-09-21 13:00 through 2023-09-24 23:00**, is masked: exclude affected targets and every row whose selected Yellow history features depend on that interval. Seasonal MASE history is covered too. This is a data-quality exclusion, not zero filling or demand imputation. Independent FHVHV base rows are unchanged; cross-service models using Yellow history must apply the mask too.
- For consistent comparisons, other model owners can reuse `baseline_models.load_inputs(...)`, which reads and verifies the saved quality flag and returns the original-scale predictors with the common quality mask. Alternatively, filter on the Boolean column named by `feature_manifest.json["quality_flags"][feature_key]` before selecting X from the explicit JSON feature list. Flags must never be predictors. The log transformation occurs only inside `linear_model()` and is not imposed on tree models. Policy version, exclusions, and preprocessing are saved in each run config. Compare model families on the same per-service rows; own-service vs combined-service comparisons must use the intersection of both validity flags.
- Revised and shared-policy results are in new `revised_*` / `shared_*` run directories; the earlier runs and Claude diagnostics are preserved. Changes to feature form and data coverage mean old/new metrics are not a controlled single-change comparison. Claude's fixed-row diagnostic variants provide that comparison.
- Lasso's KKT check now requires residual `<= 1e-3 * alpha + 1e-8`, rather than a fixed absolute tolerance. Selected-alpha validation scores remain tuning scores. The 2024 test remains unused.

Both notebooks use relative paths. In Colab, clone the full repository and change into its folder before running. Generated data, features, and local archives are ignored by Git. Weather assumes prior-hour reports are accessible by the next hour; DST-ambiguous and nonexistent hours and affected histories are excluded.

### RF / XGBoost handoff

After rerunning notebook 02, the common input selection is:

```python
import json
import pandas as pd

feature_sets = json.load(open("features_v2/feature_sets.json"))
manifest = json.load(open("features_v2/feature_manifest.json"))
features = pd.read_parquet("features_v2/features.parquet")
key = "yellow_base"  # or fhvhv_base / yellow_plus_fhvhv / fhvhv_plus_yellow
service = key.split("_", 1)[0]
flag = manifest["quality_flags"][key]
model_data = features.loc[features[flag]].copy()
X = model_data[feature_sets[key]]
y = model_data[feature_sets["targets"][service]]
```

Reuse `baseline_models.VALIDATION_SPLITS` and the count-scale MAE/RMSE/MASE definitions in `score` / `training_statistics`. Fit encoders and all learned preprocessing only within training folds. Zone IDs are categorical. Do not random-shuffle the time split. Preserve 2024 for a final group evaluation. For a cross-service feature comparison, select the intersection of the two flags before any fit or metric-scale calculation.
