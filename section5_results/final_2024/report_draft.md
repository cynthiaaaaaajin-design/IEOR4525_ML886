# Section 5 — 2024 final evaluation

We compared five next-hour pickup forecasting models on the January–December 2024 holdout. Each service was modeled separately. We refit the models on eligible January–December 2023 observations with the specifications frozen from the five expanding July–November 2023 validation folds. The 2024 forecasts used observed inputs available before each forecast hour, including prior hours in 2024.

The Lasso penalty was 0.000001 for each service. The tuned random forests used 100 trees, a feature subsampling fraction of 0.2, and minimum leaf sizes of five for Yellow Taxi and three for FHVHV. The XGBoost fits used the lowest validation MAE candidates, trial 020 for Yellow Taxi and trial 021 for FHVHV. The median of the five validation stopping rounds fixed the final fits at 385 and 499 rounds, respectively.

## Annual test results

| Service | Model | MAE | RMSE | MASE |
| --- | --- | ---: | ---: | ---: |
| Yellow Taxi | Historical mean | 4.2176 | 14.9652 | 1.3671 |
| Yellow Taxi | OLS | 3.3416 | 11.5661 | 1.7679 |
| Yellow Taxi | Lasso | 3.3420 | 11.5686 | 1.7674 |
| Yellow Taxi | Random forest | 2.8488 | 9.4135 | 1.3722 |
| Yellow Taxi | XGBoost | **2.7084** | **8.8240** | **1.2734** |
| Ride-hailing (FHVHV) | Historical mean | 15.5954 | 32.1463 | 0.8870 |
| Ride-hailing (FHVHV) | OLS | 12.7178 | 25.9893 | 0.8181 |
| Ride-hailing (FHVHV) | Lasso | 12.7180 | 25.9907 | 0.8181 |
| Ride-hailing (FHVHV) | Random forest | 11.0352 | 21.1389 | 0.6790 |
| Ride-hailing (FHVHV) | XGBoost | **10.4646** | **20.0255** | **0.6497** |

## Interpretation

XGBoost had the lowest pooled MAE, RMSE, and MASE for both services. Its MAE was lower than the next-best model, Random Forest, by 4.9% for Yellow Taxi and 5.2% for FHVHV. It also had the lowest MAE in each of the twelve test months for both services.

For Yellow Taxi, the historical mean ranked second by MASE and fifth by MAE. MAE weights errors in pickup units equally, while MASE scales each error by the zone's historical weekly-naive error. The choice of metric therefore changes the rankings below XGBoost.

Yellow Taxi used 2,040,091 eligible training rows and FHVHV used 2,169,224. All five models per service scored the same 2,165,542 zone-hours across all twelve months. Annual scores pool the eligible rows directly. The seasonal MASE denominator is each zone's mean absolute weekly-naive error estimated on 2023 training data. Coverage was 99.24% for Yellow Taxi and 99.24% for FHVHV.

The detailed tables include errors by borough, hour of day, zone demand tier, busy status, and month. Demand tiers use 2023 average zone pickups. Busy observations exceed the service's 2023 95th percentile of pickups.

![2024 annual test metrics across the five models](model_comparison_2024.png)
