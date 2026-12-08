# Tuned Random Forest validation

Open `09_random_forest_tuned.ipynb` at the repository root to read the executed report. No fitting is performed by default. This directory is additive: existing untuned, XGBoost, Section 2 and Section 5 files are not changed.

- `summary.csv`, `metrics.csv`: selected models, equal-fold and individual July–November 2023 validation scores.
- `selected_params.csv`, `run_config.json`: authoritative final choices, encoding, selection rules, source references and reconstructed keyed fingerprints. Both services use feature fraction 0.2; do not use the historical automatic continuation state's FHVHV 0.25 choice.
- `trials.csv`, `all_candidate_fold_metrics.csv`, `history/`: completed screens, sensitivity checks, runtime settings and process log. Intermediate predictions are omitted.
- `feature_importance*.csv`, `error_breakdowns.csv`, `figures/`: interpretation and group evaluation inputs.
- `validation_predictions.zip`: ten selected fold prediction files. Models themselves are not serialized.
- `prediction_manifest.json`: Section 5-compatible RF-only fragment; paths are relative to the repository root after extraction. Merge its entries into the evaluator's all-model manifest without replacing other models.

From the repository root, extract with:

```python
from pathlib import Path
import zipfile
p = Path("sections_3_4_results/random_forest_tuning")
with zipfile.ZipFile(p / "validation_predictions.zip") as archive:
    archive.extractall(p / "predictions")
```

For exact chosen-configuration replay, provide the three matching `features_v2/` files, install `requirements-trees.txt`, and use a new local output directory:

```bash
python replay_rf_trial.py --service yellow --split val_2023_07 --output-dir results/rf_replay_yellow_july
```

Omit `--split` for all five folds. The replay validates a keyed selection-period fingerprint; appending 2024 data alone does not change that identity. It never evaluates 2024. Source inputs were fingerprinted at packaging, not during the historical fits; prediction keys, targets, metric scales and scores were independently checked against the current data. The original search scripts and their source snapshots are retained for process reproducibility.

All scores are adaptive validation evidence. The encoding, sampling, parallelism and parameters changed together; differences from the original baseline do not isolate one change. Integer category codes impose arbitrary numeric ordering. Importance is descriptive, not causal. Yellow's count MAE improved while MASE worsened. Runtime is fit time, not total pipeline or peak memory. No 2024 final-test run is included.

## Upload boundary

Copy the contents of `RF_upload/` into the repository root on an RF branch: one report notebook, two Python files, and this new result directory. Do not replace existing team files. The report reads saved results without training. Replay uses the repository’s existing shared helpers and requirements; raw data, environments, local notes and historical predictions are not included.
