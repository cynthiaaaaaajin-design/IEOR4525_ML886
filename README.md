# NYC Taxi Demand Forecasting

## Submission review and contributor-organized package

The December 13 submission review is in [submission_review/REVIEW.md](submission_review/REVIEW.md), with suggested report edits in [submission_review/report_patch.tex](submission_review/report_patch.tex). The local integration includes the completed Section 5A analysis. [Section 2 supplementary evidence](section2_results/supplementary/README.md) supports the report's Appendix D.3.

To create a contributor-organized archive without breaking the code's relative paths:

```bash
python tools/build_submission.py --output output/submission/ML886_submission_candidate \
  --report /absolute/path/to/the/reviewed/report.pdf
```

Use a new output directory. The package's `prepare_workspace.py` verifies file hashes and restores the runnable original layout into a new directory. The report snapshot is copied unchanged; apply the review corrections in the report source before labeling it final. Contributor folders are a navigation aid, and shared contributions remain shared.

Predict next-hour pickups by NYC taxi zone using historical demand, calendar, nearby-zone demand, weather, recent drop-offs, and completed-trip duration. Compare each service's own history with information from both yellow taxis and high-volume ride-hailing vehicles.

Project models: historical mean, linear regression, Lasso, random forest, and XGBoost. Use expanding time validation in 2023 and a separate 2024 test. Report MAE, RMSE, seasonal MASE, and errors by borough, hour, and demand level. Vehicle repositioning is optional.

**Section 2 report:** open **05_section2_report.ipynb** for the consolidated, executed analysis of historical mean, OLS, and Lasso. It contains methods, quality/coverage disclosures, six figure panels, metric interpretation, high-volume errors, timing, and a group handoff checklist. All notebook text, runtime messages, report analysis and figures are in English. The report also explains feature/window choices and one-hot encoding, summarizes Lasso coefficient retention across folds and includes an assignment-alignment checklist. Month is represented by shared sine/cosine calendar predictors; later-period testing and the remaining group experiments are marked pending. Set `RUN_TRAINING=True` to rebuild experiments from prepared features; the default reads the saved revised runs. Exported tables and PNG/SVG figures go to `results/section2_report/<run>/`. The notebook embeds its executed outputs, so it can be read without rerunning; rerunning still requires the repository helpers and saved runs or prepared features.

## Sections 3–4: Random Forest and XGBoost baseline

Install `requirements-trees.txt` in a separate virtual environment. Its pinned NumPy, pandas, and scikit-learn versions are lower than those recorded in the saved Section 2 runs; installing them into the same environment changes that environment.

Open [the executed Sections 3–4 notebook](06_random_forest_and_xgboost_untuned.ipynb) to view the 20 untuned runs on the shared July–November 2023 folds. The notebook reads the committed [fold metrics](sections_3_4_results/untuned/metrics.csv), [compute costs](sections_3_4_results/untuned/fold_costs.csv), and [run configuration](sections_3_4_results/untuned/run_config.json). XGBoost tuning is documented in the next section. The tuned tree models appear in the [2024 final comparison](#section-5--2024-final-evaluation).

To reproduce a fold, use the three matching notebook 02 exports in `features_v2/` and install the tree-model dependencies. On macOS, XGBoost also needs an OpenMP runtime such as Homebrew's `libomp`. The shared v4 feature lists and validity flags must be present. The run configuration records hashes for the specific 2023 export used for the saved results.

```bash
python -m pip install -r requirements-trees.txt
python tree_models.py --service yellow --model xgboost --split val_2023_07 \
  --output-dir results/trees/reproduction
```

Choose `yellow` or `fhvhv`, `random_forest` or `xgboost`, and one of the five documented split IDs. The command saves metrics and prediction Parquet files organized by service and fold. Per-row predictions for the original run are available separately for the evaluation team.

## Section 4: XGBoost tuning

Open [the executed XGBoost tuning notebook](07_xgboost_tuned.ipynb) for the search strategy, parameter ranges, timing, and interpretation of 44 candidates and 220 evaluations across the five shared 2023 folds. The results folder contains [candidate summaries](sections_3_4_results/xgboost_tuning/trials.csv), [all candidate-fold scores](sections_3_4_results/xgboost_tuning/all_candidate_fold_metrics.csv), [shortlisted fold scores in the Section 2 schema](sections_3_4_results/xgboost_tuning/metrics.csv), and [run settings](sections_3_4_results/xgboost_tuning/run_config.json). The shortlisted model identifiers keep the two Yellow candidates distinct for comparison. Shortlisted fitted fold models, category encodings, and zone-hour predictions are available separately for the evaluation team.

Use the dependencies and shared input files described above to replay any candidate. The replay checks the original input file hashes. The optional `--split` runs a single fold, while omitting it replays all five. The original search runner also uses Optuna 4.3.0 and records results in SQLite.

```bash
python replay_xgb_trial.py --service yellow --trial 20 --split val_2023_07 \
  --output-dir results/trees/yellow_trial_020_replay
```

## Section 5A: Model comparison and error analysis

Open [08_section5_model_comparison.ipynb](08_section5_model_comparison.ipynb) for the executed prediction-level five-model validation analysis and separate 2024 test summary. It uses tuned RF and tuned XGBoost, audits common zone/hour keys, and reports group errors, signed validation bias, Manhattan evening rush and zone-relative busy periods. [Reproduction guide](section5/README.md) documents replay versions and the distinction between validation and final test evidence.

Compact validation results are in `section5_results/evaluation_validation/`; the separately audited final summary is in `section5_results/evaluation_final_2024/`. The final summary reuses the group's existing `final_2024/` results without refitting. Final signed bias and the Manhattan intersection require the original final prediction files and are not inferred from marginal tables. Xin's training-data experiments remain separate.

## Current Section 2 validation results

The full five-fold run `validation_20261207_173957` regenerates both services with the current code. The [English analysis](section2_results/analysis.md), [fold metrics](section2_results/validation/lasso/section2_fold_metrics.csv), [summary](section2_results/validation/lasso/section2_summary.csv), figures, and compact baseline/Lasso configurations are committed under `section2_results/`. These are July–November 2023 validation metrics, not 2024 test scores. The new headline metrics exactly reproduce the previous saved results.

Matching baseline/Lasso input fingerprints and the selected alpha mapping are now recorded. With unchanged matching prepared inputs and specification, `section2_results/validation/lasso` is ready to supply selection metadata for the later frozen-protocol final evaluation; another validation run is not required. The [Section 2 prediction archive](section5_validation_handoff/section2_validation_predictions.zip) shares all 30 Historical Mean/OLS/Lasso validation prediction files and their run configs. Fitted fold models and the original outputs remain in the local `results/` directories. The notebook defaults point to this new run and keep training and final testing disabled when reading its saved outputs.

## Section 5 — Training-data experiments

Open [the executed training-data notebook](08_section5_training_experiments.ipynb) for the experiment overview, tables, and figure gallery. The experiments compare cross-service inputs, historical window length, fitting-row count within the same window, historical coverage at a fixed row count, and the sensitivity of the Yellow Taxi dropoff finding to the team's tuned XGBoost. They use the five July–November 2023 validation folds.

The [analysis and reproduction commands](section5_results/analysis.md) link to the saved metrics, run settings, and figures. Use the tree-model environment and matching notebook 02 exports to rerun `section5_training_experiments.py`. The notebook displays saved outputs without fitting models.

## Section 5 — 2024 final evaluation

The five models were refit on eligible 2023 rows using frozen specifications and scored on the same 2,165,542 eligible 2024 zone-hours per service. Open the [report draft](section5_results/final_2024/report_draft.md), [annual metrics](section5_results/final_2024/metrics_2024.csv), [comparison figure](section5_results/final_2024/model_comparison_2024.png), and [error breakdowns](section5_results/final_2024/error_breakdowns_2024.csv). The [run configuration](section5_results/final_2024/run_config.json) records the frozen settings and data fingerprints.

To reproduce the evaluation, install `requirements-trees.txt` and use a notebook 02 export that covers both years and matches the recorded selection inputs. The runner checks the 2023 input fingerprints before fitting. It saves metrics and per-zone-hour predictions to a new local output directory.

```bash
python section5_final_evaluation.py --evaluate-2024 --output results/section5_final_2024_rerun
```

## Minimal reproduction

### A. Read the report without rerunning anything

Open **05_section2_report.ipynb** on this branch. Its saved outputs include the analysis, tables, and six figures. No data download or local installation is needed to read it.

### B. Reproduce Section 2 from the shared prepared features (recommended)

1. Get this branch and install the modeling dependencies. Python 3.12 was used for the recorded experiments:

   ```bash
   git clone --branch main https://github.com/cynthiaaaaaajin-design/IEOR4525_ML886.git
   cd IEOR4525_ML886
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements-baselines.txt
   ```

   If the repository is already cloned, switch to `main` and pull its latest changes instead of cloning again.

2. Obtain the following **three matching files from the updated notebook 02**, and place them here:

   ```text
   features_v2/
     features.parquet
     feature_sets.json
     feature_manifest.json
   ```

   Use the current shared-policy export: the Parquet must contain the four validity flags, and the JSON predictor lists must include `month_sin` and `month_cos` instead of raw `month`. Do not mix files from different exports. No raw trip files or saved model-result directories are needed for this route.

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
| Yellow | 3.47 | 2.90 | 2.90 |
| FHVHV | 14.95 | 12.47 | 12.47 |

The 2024 model test remains disabled throughout this route. Package versions and source manifests are recorded in each generated run configuration.

### C. Rebuild the prepared features when they are not shared

- If `nyc_taxi_data_v2/` is already available from notebook 01, install the preparation dependencies listed below, run **02_feature_engineering.ipynb**, then follow route B from step 3.
- Otherwise, install both the preparation and modeling dependencies, run **01_data_preparation.ipynb**, then **02_feature_engineering.ipynb**, then follow route B from step 3. This downloads about 13 GB of trip data; it is unnecessary when the three prepared feature files are available.

For a quick code check without downloading any trip data, run `python -m unittest discover -s tests -v` after installing the modeling dependencies. Final-test API checks use synthetic data only and do not evaluate real 2024 outcomes.

### Final 2024 evaluation: implemented, disabled by default

`run_lasso(...)` remains the **2023 validation/alpha-selection** function. The separate `evaluate_lasso_2024(...)` function now supports the later final evaluation:

1. Read exactly one frozen alpha per service from the validation run's `selected_alphas.csv` and verify that it matches `run_config.json["selected_alphas"]`. A different grid member is not accepted as a substitute.
2. Require all five canonical July–November 2023 validation folds, the current shared input policy, identical feature lists, and matching keyed selection-era input fingerprints. A single-fold smoke run is not eligible.
3. Refit all encoders, scales, coefficients, MASE scales, and grouping thresholds on **all eligible January–December 2023 rows**. Fit only that single stored alpha; no new alpha search is performed.
4. Evaluate on the eligible rows throughout 2024 and export pooled annual metrics, monthly/group breakdowns, predictions, coefficients, fitted models, and provenance to a new directory. Earlier observed 2024 demand may be used as history for subsequent one-hour-ahead forecasts; this is not a year-ahead forecast made in December 2023.

Notebook 05 includes an optional `RUN_FINAL_TEST=False` cell that calls this function and evaluates the other Section 2 models on the same final split. Leave it false during validation work. Once the group has frozen all specifications, set it true for the final evaluation; do not revise alpha or the feature specification based on the resulting test scores.

The standalone Lasso call is:

```python
from lasso_models import evaluate_lasso_2024

final_metrics, final_breakdowns = evaluate_lasso_2024(
    selection_dir="section2_results/validation/lasso",
    feature_dir="features_v2",
    output_dir="results/lasso_final_2024/<a_new_run_name>",
    evaluate_2024=True,  # explicit opt-in; the default rejects final evaluation
)
```

The final evaluator verifies that all twelve training and testing months are represented, subject to the documented hourly quality exclusions. Both the baseline runner and the Lasso final evaluator write all services to a temporary sibling directory; each run directory is published only after every requested service succeeds. Failure removes the staged artifacts, and reusing a nonempty output directory is rejected.

**Selection integrity and export extension.** `run_lasso` records a SHA-256 fingerprint per service over eligible, keyed rows in the union of selection training/evaluation windows (January–November 2023 for the canonical folds). It includes the ordered predictor specification, target, pickup counts, seasonal MASE history, grouping inputs, time splits, and shared policy. Sorting by hour/zone and canonical serialization make it independent of Parquet row order and ordinary numeric storage types. Appending December 2023 or 2024 can update coverage/manifest totals without invalidating selection. Changing a selection-era feature, target, key, or eligible row invalidates it. December 2023 is intentionally outside alpha selection and enters the later full-year refit.

Baseline and Lasso validation runs use the same fingerprint function in `baseline_models.py`. Baselines save `input_fingerprints`; Lasso saves `selection_fingerprints`. When combining their scores, `run_lasso(..., baseline_dir=...)` requires matching per-service fingerprints, including time splits, predictor lists and policy. Descriptive manifest totals may differ after a later export extension.

The current committed validation snapshot already contains these integrity fields and the recorded alpha mapping. Older saved validation reports remain valid historical results, but configs missing those fields cannot be used for final evaluation. Regenerate such runs rather than manually adding integrity fields. If the prepared inputs or specification change, rerun full five-fold 2023 selection; for a combined baseline/Lasso comparison, regenerate baselines too. Notebook 05 with `RUN_TRAINING=True` runs both in the correct order. To create a separate new selection run from prepared `features_v2/`:

```python
from lasso_models import run_lasso
run_lasso(feature_dir="features_v2", output_dir="results/lasso/<a_new_2023_run_name>")
```

For a newly generated run, use its directory as `selection_dir` instead of the committed snapshot in the final call above. Alternatively, set `RUN_TRAINING=True` in notebook 05 to regenerate both baseline and Lasso validation runs; leave `RUN_FINAL_TEST=False` until the group freezes its protocol. `load_inputs` now strictly rejects exports without the current policy, per-feature-set quality flags, and cyclic month predictors; regenerate those exports with notebook 02.

The Lasso API has been tested with synthetic full-year inputs. The [2024 final comparison](#section-5--2024-final-evaluation) includes the real-data Lasso results alongside the other four models.

**Reporting Lasso correctly:** both services currently select alpha `1e-6`, the lower boundary of the searched grid. Lasso is practically OLS-like at these weak penalties, rather than mathematically identical to unpenalized OLS. Report the coefficient-retention analysis as a regularization diagnostic, not successful feature selection. The name `selected_coefficients.csv` means coefficients at the selected alpha, not a small selected subset of predictors.

## Detailed usage

Clone the repository and work from its folder. Install the dependencies once:

```bash
python -m pip install "numpy<3" "pandas>=2.2,<3" pyarrow duckdb shapely pyproj pyshp
```

1. Run all cells in **01_data_preparation.ipynb**. It downloads TLC trips for 2023–2024 plus December 2022 warmup, prepares hourly zone aggregates, and obtains NOAA weather, holidays, and zone neighbors. Outputs go to `nyc_taxi_data_v2/`. The default includes yellow, green, and FHVHV trips; green is optional. Full trip downloads total about 13 GB, processed one month at a time. Raw trip files are deleted after successful aggregation unless `KEEP_RAW_FILES=True`.
2. Run all cells in **02_feature_engineering.ipynb**. It builds lagged, rolling, neighbor, weather, drop-off, and completed-trip duration features. Outputs go to `features_v2/`: `features.parquet`, `feature_sets.json`, and `feature_manifest.json`. The shared feature lists include cyclic month predictors (`month_sin`, `month_cos`) rather than raw month indicators. The Parquet includes per-feature-set quality flags; all model owners must use the relevant flag before training/evaluation. See the contract below and the notebook's RF/XGBoost example.
3. Install `python -m pip install -r requirements-baselines.txt`, then run **03_baselines.ipynb** for historical mean and ordinary linear regression. It displays the saved run for yellow and FHVHV by default; set `RUN_TRAINING=True` to create a new run. It uses five expanding 2023 validation folds and keeps the 2024 final test disabled until explicitly enabled. See the notebook for the target, baseline, and MASE definitions. The implementation is in `baseline_models.py`; no fitting or downloads happen on import.
4. Run **04_lasso_and_section2.ipynb** for Lasso regularization analysis and the Section 2 comparison. Its default displays the saved real-data run. For retraining, first generate a baseline run with the current code, point `BASELINE_DIR` to it, then set `RUN_TRAINING=True`; notebook 05 can regenerate both together. `lasso_models.py` evaluates thirteen alpha values on the same five 2023 folds, scales every encoded column within training, and selects one alpha per service by mean validation MAE. Selected-alpha validation metrics are tuning scores, not independent test results; 2024 remains untouched. The notebook exports regularization and coefficient-path figures plus a short report draft.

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

`model_input_policy.py` defines the common input policy. Notebook 01 and the base feature calculations in 02 remain unchanged. Notebook 02's model-input export adds four validity flags plus two cyclic month columns to the shared default predictor lists; all previously exported feature values and rows are preserved:

- Linear regression and Lasso apply `log1p` to nonnegative demand-count predictors. Signed `trend3` becomes `log1p(recent three-hour mean) - log1p(previous three-hour mean)`. Weather and duration stay on their existing scales. Transformations are deterministic; scaling still fits within each training fold.
- All model families use `month_sin` and `month_cos` as ordinary numeric predictors. Raw `month` remains available for analysis but is not selected or one-hot encoded. This retains the requested month information without aliasing an unseen month to January. See the migration details below.
- Yellow's documented source-coverage anomaly, **2023-09-21 13:00 through 2023-09-24 23:00**, is masked: exclude affected targets and every row whose selected Yellow history features depend on that interval. Seasonal MASE history is covered too. This is a data-quality exclusion, not zero filling or demand imputation. Independent FHVHV base rows are unchanged; cross-service models using Yellow history must apply the mask too.
- For consistent comparisons, other model owners can reuse `baseline_models.load_inputs(...)`, which reads and verifies the saved quality flag and returns the original-scale predictors with the common quality mask. Alternatively, filter on the Boolean column named by `feature_manifest.json["quality_flags"][feature_key]` before selecting X from the explicit JSON feature list. Flags must never be predictors. The log transformation occurs only inside `linear_model()` and is not imposed on tree models. Policy version, exclusions, and preprocessing are saved in each run config. Compare model families on the same per-service rows; own-service vs combined-service comparisons must use the intersection of both validity flags.
- Experiment outputs are stored in separate run directories. Changes to both feature form and sample coverage are not controlled single-change comparisons. The cyclic-month comparison in notebook 05 holds training/evaluation rows fixed; earlier experiments are retained separately for reproducibility.
- Lasso's KKT check now requires residual `<= 1e-3 * alpha + 1e-8`, rather than a fixed absolute tolerance. Selected-alpha validation scores remain tuning scores. The 2024 test remains unused.

Both notebooks use relative paths. In Colab, clone the full repository and change into its folder before running. Generated data, features, and local archives are ignored by Git. Weather assumes prior-hour reports are accessible by the next hour; DST-ambiguous and nonexistent hours and affected histories are excluded.

### Monthly seasonality: current encoding and migration (policy v4)

The assignment requests month as a predictor. The shared export now represents it with:

```python
month_sin = np.sin(2 * np.pi * (month - 1) / 12)
month_cos = np.cos(2 * np.pi * (month - 1) / 12)
```

`month` is the known calendar month, from 1 to 12. January maps to `(0, 1)`, April to `(1, 0)`, July to `(0, -1)`, and December is close to January on the annual circle. No target values or learned statistics are used to create these columns. They enter linear regression, Lasso, Random Forest, and XGBoost as numeric predictors; **do not one-hot encode or log-transform the two cyclic columns**. Any model scaling is fitted within each training fold.

The change has three stages:

1. The original linear model used month one-hot indicators. Each expanding fold validated on an unseen month, which encoded as all zero and aliased the dropped January reference.
2. Policy v3 temporarily omitted month from the shared default feature lists. Those no-month experiments are retained as an archived comparison.
3. **Current policy v4** uses `month_sin` and `month_cos` in every shared feature list, satisfying the month-feature requirement with a smooth annual seasonal representation. This assumes a sinusoidal seasonal component; it is not equivalent to unrestricted month-specific effects and does not guarantee better accuracy.

Only notebook 02's model-input export and the shared policy helper need this change. Notebook 01 does not need to be rerun when `nyc_taxi_data_v2/` is already available. The two cyclic columns are added; the original `month`, historical features, targets, rows, four validity flags, and time windows are preserved. Default base lists have **29 predictors** and cross-service lists have **45 predictors**, before one-hot expansion. The full table has **55 columns**, including targets and quality flags; never use all columns as predictors.

**What each teammate needs to do:**

- Pull this branch and rerun notebook 02 with the existing prepared data, or obtain all three files from the same new `features_v2/` export.
- Check that `feature_manifest.json["model_input_policy"]["version"]` is `v4_shared_quality_flags_cyclic_month` and `month_encoding.columns` contains both cyclic names. Policy checks reject stale flagged exports; do not mix old and new JSON/Parquet files.
- Retrain models using the new JSON predictor list and the same quality flags, expanding folds, target, and metrics. For cross-service comparisons, continue to use the intersection of the two validity flags.
- Reproduce Section 2 by setting `RUN_TRAINING=True` in notebook 05. Both OLS and the full Lasso alpha grid must be rerun; the earlier selected alpha is not automatically reused.
- Keep 2024 unused for model selection. The current update uses 2023 validation only.

#### Recorded effect of adding cyclic month

The v4 run uses exactly the same training/evaluation rows and original feature values as the preceding v3 no-month run; only the two calendar predictors are added. Both models and the full Lasso alpha grid were rerun on 2023 validation. Equal-fold mean MAE:

| Service | Model | No month (v3) | Cyclic month (v4) |
|---|---|---:|---:|
| Yellow | OLS | 2.89265 | 2.90036 |
| Yellow | Lasso | 2.89262 | 2.90055 |
| FHVHV | OLS | 12.47373 | 12.47249 |
| FHVHV | Lasso | 12.47383 | 12.47314 |

The changes are small: Yellow count MAE is slightly higher, while FHVHV is essentially unchanged. Historical Mean and seasonal-naive results are unchanged. Cyclic month is included to represent the requested calendar information explicitly, not to claim a universal accuracy gain. These are validation comparisons; 2024 remains unused for model evaluation. Notebook 05 includes the recorded comparison when the archived no-month run is available locally; that archive is not needed to reproduce the current v4 models.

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
