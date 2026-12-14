# NYC Taxi Demand Forecasting — ML886

The repository is organized into the six report sections:

- `sec1_data_features/` — data preparation and feature engineering
- `sec2_hm_ols_lasso/` — Historical Mean, OLS and Lasso
- `sec3_random_forest/` — Random Forest
- `sec4_xgboost/` — XGBoost
- `sec5_evaluation/` — model comparison and controlled training-data experiments
- `sec6_or_extension/` — vehicle repositioning

Each section contains its code, notebooks and available saved results. Common helpers, dependencies, tests and validation archives are in `shared/`.

Before running scripts or notebooks, restore their original relative paths into a new directory:

```bash
python3 prepare_workspace.py --output ../ML886_reproduction
cd ../ML886_reproduction
```

Read the restored `README.md` for dependency installation, data acquisition and per-section reproduction commands. The original instructions are also preserved in [shared/REPRODUCTION_ORIGINAL.md](shared/REPRODUCTION_ORIGINAL.md). The full README rewrite will be handled next.

`MANIFEST.json` maps the organized files to their original execution paths and records SHA-256 hashes. Running `python3 prepare_workspace.py` without `--output` verifies the manifest only. Shared feature archives cover 2023 validation; the 2024 evaluation needs a matching extended feature export. The current report is maintained in Overleaf.
