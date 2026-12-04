# NYC Taxi Demand Forecasting

Predict next-hour pickups by NYC taxi zone using historical demand, calendar, nearby-zone demand, weather, recent drop-offs, and completed-trip duration. Compare each service's own history with information from both yellow taxis and high-volume ride-hailing vehicles.

Project models: historical mean, linear regression, Lasso, random forest, and XGBoost. Use expanding time validation in 2023 and a separate 2024 test. Report MAE, RMSE, seasonal MASE, and errors by borough, hour, and demand level. Vehicle repositioning is optional.

## Usage

Clone the repository and work from its folder. Install the dependencies once:

```bash
python -m pip install "numpy<3" "pandas>=2.2,<3" pyarrow duckdb shapely pyproj pyshp
```

1. Run all cells in **01_data_preparation.ipynb**. It downloads TLC trips for 2023–2024 plus December 2022 warmup, prepares hourly zone aggregates, and obtains NOAA weather, holidays, and zone neighbors. Outputs go to `nyc_taxi_data_v2/`. The default includes yellow, green, and FHVHV trips; green is optional. Full trip downloads total about 13 GB, processed one month at a time. Raw trip files are deleted after successful aggregation unless `KEEP_RAW_FILES=True`.
2. Run all cells in **02_feature_engineering.ipynb**. It builds lagged, rolling, neighbor, weather, drop-off, and completed-trip duration features. Outputs go to `features_v2/`: `features.parquet`, `feature_sets.json`, and `feature_manifest.json`. Use the JSON feature lists when training.

Both notebooks use relative paths. In Colab, clone the full repository and change into its folder before running. Generated data, features, and local archives are ignored by Git. Weather assumes prior-hour reports are accessible by the next hour; DST-ambiguous and nonexistent hours and affected histories are excluded.
