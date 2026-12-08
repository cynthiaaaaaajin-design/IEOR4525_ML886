# Random Forest tuning findings

Both final models use 100 trees, unlimited depth, full-size bootstrap draws, seed 42 and integer-coded predictors. FHVHV uses minimum leaf size 3; Yellow uses 5. Each split considers floor(0.2 × 29) = 5 predictors. The shared availability policy and expanding July–November 2023 folds are retained.

FHVHV mean validation MAE fell from 11.6564 to 11.0740 (about 5.0%); RMSE is 21.3068 and MASE 0.7052. Yellow MAE fell from 2.5860 to 2.4567 (about 5.0%); RMSE is 8.1836 and MASE 0.9583. Yellow baseline MASE was 0.9331, so its scaled-error result deteriorated despite lower count MAE. Do not claim improvement on every metric. XGBoost's recorded MAE-leading models remain lower on both services.

The process moved from one-hot depth/leaf screening and feature subsampling to dense integer coding with all CPU cores. Quarter-size bootstrap draws reduced cost, but full-size draws improved validation accuracy in the later search. Search first focused on FHVHV, then tuned Yellow separately and checked its MAE–MASE trade-off. A single earlier 300-tree forest supplied a prefix-ensemble curve; 100 to 200 trees improved July MAE only about 0.25% for that earlier specification, not necessarily the final one.

An additional boundary search tried feature fractions below 0.25. FHVHV 0.2 improved five-fold MAE by about 0.25%, below the 0.3% continuation threshold, so searching stopped. The documented final decision still selects this lower-MAE completed configuration; the old continuation-state CSV retained 0.25 and is not the final selection authority. Yellow 0.2 improved five-fold MAE by about 0.72%; smaller fractions then worsened the July screen and search stopped.

The final selected five folds took about 6.5 minutes of fitting for FHVHV and 4.1 minutes for Yellow on the recorded machine. This excludes encoding/export, and the speed comparison also changes encoding, row sampling, parallelism and tree settings. Estimated forest structure can reach several GB; peak memory was not measured.

Predictor importance uses mean decrease in impurity and is affected by cardinality, numeric category ordering and correlated histories. Results are associations. Model and representation choices repeatedly used 2023 validation; these scores are not independent test estimates. The 2024 test remains reserved.
