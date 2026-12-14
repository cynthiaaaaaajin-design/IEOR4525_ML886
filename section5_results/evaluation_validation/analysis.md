# Section 5A: completed validation error analysis

All five models are aligned on 765,593 Yellow and 894,726 FHVHV zone-hours across July–November 2023. All 50 model/service/fold entries have zero dropped rows. Actuals, MASE scales, demand tiers, busy flags and borough labels agree. HM/OLS/Lasso/XGBoost reuse saved predictions; tuned RF replays the frozen published settings with matching selection inputs. Its replay versions and per-fold metric differences are saved; RF fold MAE differs from the published snapshot by approximately −0.0189 to +0.0149 pickups. These are disclosed reproduction differences, not a new tuning result.

## Overall

Equal-month validation MAE is 2.38191 for Yellow XGBoost versus 2.46000 for tuned RF; FHVHV scores are 10.61005 versus 11.07545. OLS and Lasso remain nearly tied. Each model's complete metrics are in `aligned_equal_fold.csv`; full monthly results and the original published-score comparison are retained separately. Validation scores informed prior parameter selection and are not independent final-test evidence.

## Manhattan evening commute

For Monday–Friday hours 16–19, XGBoost remains the lowest-MAE model. Yellow MAE is 10.22394, compared with tuned RF's 10.60674, on 24,357 rows. FHVHV MAE is 17.27482 versus RF's 18.68334 on 27,945 rows. XGBoost mean prediction-minus-actual bias is −0.57109 for Yellow and −1.72290 for FHVHV. OLS/Lasso bias is around −6 to −7 pickups per zone-hour. The OR study uses a different 17–19-hour slice.

## Locally busy observations

Zone-relative busy means actual demand above that zone's training q95; unseen or nonpositive thresholds are ineligible. XGBoost has the lowest MAE on this slice: 11.04087 for Yellow (20,326 rows) and 27.91529 for FHVHV (43,165 rows). Mean bias is −8.85415 and −22.03207. Every model underpredicts on average here. Thresholds use only the January-to-cutoff training data and are exported by zone/fold. These slices identify local high demand, not the cause of an external event.

## Artifacts and limits

`aligned_group_pooled.csv` and `aligned_group_folds.csv` cover borough, local hour, weekday/weekend, training-zone demand tier, global high volume, local busy status and the predefined Manhattan case. They include n, mean actual, MAE/RMSE/MASE, bias and underprediction rate. The fixed zone-161 July 10–16 illustration plots actual and predicted counts without bridging excluded hours.

Pooled group metrics and equal-month overall metrics have different weights. Seasonal MASE excludes nonpositive/missing training scales with coverage disclosed. Nonrandom coverage exclusions, correlated rows and validation-driven choices limit interpretation. See the separate `evaluation_final_2024/` audit for the independently published final-test summary; no 2024 outcomes were used in this validation replay.
