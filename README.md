# NYC taxi demand forecasting

IEOR 4525 group project: predict hourly pickups by taxi zone for high-volume for-hire vehicles (FHVHV) and yellow taxis. Compare each service's own history with features from both services.

The repository includes the prepared input data and feature-engineering notebook. Generated model features are created locally. No Git LFS setup or Google Drive path is required.

## Local setup

Use Python 3.11 or 3.12. Clone the complete repository, rather than downloading only the notebook:

```bash
git clone https://github.com/cynthiaaaaaajin-design/IEOR4525_ML886.git
cd IEOR4525_ML886
python -m pip install -r requirements.txt
```

Open `nyc_taxi_features.ipynb` in VS Code or Jupyter and run all cells from the repository folder. If Jupyter is not installed:

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

Alternatively, build the same features without Jupyter:

```bash
python build_features.py
```

The notebook and command-line runner both use repository-relative paths. If running the notebook from outside the repository, first change the working directory to the cloned repository.

## Colab setup

Opening the notebook from GitHub in Colab does not download the other repository files. Run this setup cell once before running the feature notebook:

```python
!git clone https://github.com/cynthiaaaaaajin-design/IEOR4525_ML886.git
%cd /content/IEOR4525_ML886
!pip -q install -r requirements.txt
```

Then run the notebook cells, or run:

```python
!python build_features.py
```

Save or download the generated outputs before the Colab runtime is deleted. The full pipeline was tested with Python 3.12, NumPy 2.3.5, pandas 2.2.3, and PyArrow 26.0.1. Allow several GB of RAM.

## Repository contents

```text
nyc_taxi_features.ipynb             Feature definitions, validation, and generation
build_features.py                   Runs the notebook's code cells without Jupyter
requirements.txt                    Python dependencies
project_description.pdf             Course project specification
nyc_taxi_data/
  zone_hour_panel_parts/            Input panel split into seven Parquet files
  data_manifest.json                Part checksums, row counts, and packaging details
  weather_hourly.csv
  holidays.csv
  zones.csv
  zone_neighbors.csv
features/                           Generated locally; ignored by Git
```

The panel covers 263 zones and 17,544 local-clock hours during 2023–2024: 4,614,072 rows and 15 columns. The seven parts are a lossless repackaging of the supplied hourly panel, not independent datasets. Their combined Arrow table was verified equal to the original, and the notebook checks their SHA-256 hashes before reading them. The original oversized `zone_hour_panel.parquet` is not committed.

## Generated files

Running the notebook creates:

- `features/features.parquet`: 4,256,392 rows and 48 columns with the supplied data and default settings.
- `features/feature_sets.json`: explicit predictor lists: 29 columns for a single-service model and 43 for a cross-service model, before categorical encoding.
- `features/feature_manifest.json`: processing rules, exclusions, verification results, and unresolved source-data limitations.

Use the predictor lists; do not train on every numeric column. The output table also contains true contemporaneous pickup counts and log targets, which must not be used as predictors.

```python
import json
import pandas as pd

df = pd.read_parquet("features/features.parquet")
with open("features/feature_sets.json") as f:
    feature_sets = json.load(f)

X_cols = feature_sets["fhvhv_base"]
y_col = feature_sets["targets"]["fhvhv"]
train = df[df.hour < "2023-07-01"]
valid = df[(df.hour >= "2023-07-01") & (df.hour < "2023-08-01")]
X_train, y_train = train[X_cols], train[y_col]
```

## Feature and evaluation policies

- Targets are `log1p(pickups)` during the prediction hour. Demand lags and rolling windows end before that hour.
- Discard the initial 672 hours to obtain four weeks of history. Exclude ambiguous/nonexistent New York daylight-saving hours and target rows whose required histories touch those hours; this excludes a further 180,944 rows.
- Lag the supplied weather variables by one hour. Their original source and release latency are unverified, so treat them as lagged historical proxies rather than verified real-time observations.
- Exclude pickup-hour averages of full trip duration: some such trips finish after the prediction cutoff. Congestion features remain to be rebuilt from completed-trip data.
- The upstream raw-trip download/cleaning pipeline and neighbor construction were not supplied. The input panel is a prepared aggregate, not the original individual TLC trips. Packaging and feature checks do not establish the correctness of upstream aggregation.
- Retain EWR as its own category. Zones 103 and 104 have zero training-period pickups in the supplied data and should be reviewed when defining the modeling population.
- Use expanding monthly validation in 2023; reserve 2024 for final evaluation. Fit encoders, scalers, and feature selection only on training folds. Encode zone IDs as categories, not continuous values.
- Evaluate a rolling one-hour-ahead forecast. Earlier observed test-period counts may be used for later test hours. This is not a forecast of all of 2024 made at the end of 2023.
- Use `expm1` to return predictions to the count scale for count-scale metrics. Match seasonal baselines by timestamp: filtered outputs have gaps, so a row shift is not a calendar-hour lag.

TLC source reference: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
