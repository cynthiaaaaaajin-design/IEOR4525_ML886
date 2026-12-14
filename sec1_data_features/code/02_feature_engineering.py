# Exported from 02_feature_engineering.ipynb; run from the restored workspace root.
# %%
from pathlib import Path
import json

PROJECT_DIR = next((p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / "01_data_preparation.ipynb").is_file()
                    and (p / "02_feature_engineering.ipynb").is_file()), None)
if PROJECT_DIR is None or not (PROJECT_DIR / "nyc_taxi_data_v2" / "data_prep_manifest.json").is_file():
    raise FileNotFoundError("Run 01_data_preparation.ipynb first, then run from the project folder.")
DATA_DIR = PROJECT_DIR / "nyc_taxi_data_v2"
OUTPUT_DIR = PROJECT_DIR / "features_v2"
SERVICES = ["fhvhv", "yellow"]
WARMUP_HOURS = 672
WEATHER_LAG_HOURS = 1
LOCAL_TIMEZONE = "America/New_York"


# %%
import os
import numpy as np
import pandas as pd

prep = json.loads((DATA_DIR / "data_prep_manifest.json").read_text())
if prep.get("schema_version") != 2 or prep.get("validation") != "passed":
    raise ValueError("Version 2 validated preparation outputs are required.")
if not set(SERVICES).issubset(prep["services"]):
    raise ValueError("A requested service is missing from data preparation.")
STUDY_START = pd.Timestamp(prep["study_start"])
STUDY_END = pd.Timestamp(prep["study_end_exclusive"])
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
panel = pd.read_parquet(DATA_DIR / "zone_hour_panel.parquet")
weather = pd.read_csv(DATA_DIR / "weather_hourly.csv", parse_dates=["hour"])
holidays = pd.read_csv(DATA_DIR / "holidays.csv", parse_dates=["date"])
nbrs = pd.read_csv(DATA_DIR / "zone_neighbors.csv")
zones = pd.read_csv(DATA_DIR / "zones.csv")
required_completed = {f"{s}_{name}" for s in SERVICES
                      for name in ["completed_avg_dur_min", "completed_n_dur"]}
if not required_completed.issubset(panel.columns):
    raise ValueError("Missing completed-trip duration aggregates; do not use the old pickup-hour means.")
print("Data folder:", DATA_DIR)
print("Study target range:", STUDY_START, "to", STUDY_END)


# %%
WEATHER_COLS = [
    "temp_c", "wind_kmh", "precip_mm_prev_hour"
]

def local_hour_validity(hours):
    localized = hours.tz_localize(LOCAL_TIMEZONE, ambiguous="NaT", nonexistent="NaT")
    return ~localized.isna()

def validate_inputs(panel, weather, holidays, nbrs, services, zone_lookup=None):
    if not services or len(services) != len(set(services)):
        raise ValueError("SERVICES must contain unique service names.")
    required = ["zone", "borough", "hour"]
    required += [f"{s}_{c}" for s in services for c in ("pickups", "dropoffs")]
    missing = set(required) - set(panel.columns)
    if missing:
        raise ValueError(f"Missing panel columns: {sorted(missing)}")
    if panel[required].isna().any().any():
        raise ValueError("Panel keys and required counts must not contain missing values.")
    if panel.duplicated(["zone", "hour"]).any():
        raise ValueError("Duplicate zone-hour keys.")
    panel = panel.sort_values(["zone", "hour"]).reset_index(drop=True)
    hours = pd.DatetimeIndex(panel["hour"].unique()).sort_values()
    if hours.tz is not None:
        raise ValueError("This prepared-panel policy expects timezone-naive New York local timestamps.")
    expected = pd.date_range(hours[0], hours[-1], freq="h")
    if not np.array_equal(hours.to_numpy(dtype="datetime64[ns]"), expected.to_numpy(dtype="datetime64[ns]")):
        raise ValueError("Panel hours must be a continuous local-clock hourly grid.")
    zone_ids = np.sort(panel["zone"].unique())
    Z, T = len(zone_ids), len(hours)
    if len(panel) != Z * T or not np.array_equal(panel["zone"], np.repeat(zone_ids, T)):
        raise ValueError("Incomplete zone-hour grid.")
    if not np.array_equal(panel["hour"].to_numpy(), np.tile(hours.to_numpy(), Z)):
        raise ValueError("Every zone must have the same ordered hours.")
    if (panel.groupby("zone")["borough"].nunique() != 1).any():
        raise ValueError("Borough must be constant within a zone.")
    for s in services:
        for suffix in ("pickups", "dropoffs"):
            values = panel[f"{s}_{suffix}"].to_numpy()
            if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
                raise ValueError(f"Invalid nonnegative integer counts: {s}_{suffix}")
            if values.max() > 2 ** 24:
                raise ValueError("Counts exceed exact float32 integer range.")
        totals = panel.groupby(panel["hour"].dt.to_period("M"))[f"{s}_pickups"].sum()
        if (totals == 0).any():
            raise ValueError(f"Entire zero-pickup month for {s}; check missing input files.")
    if weather["hour"].duplicated().any():
        raise ValueError("Duplicate weather hours.")
    if set(WEATHER_COLS) - set(weather.columns):
        raise ValueError("Missing weather columns.")
    w = weather.set_index("hour").reindex(hours)
    if not pd.DatetimeIndex(hours).isin(pd.DatetimeIndex(weather["hour"])).all():
        raise ValueError("Weather must include every panel hour, with explicit NaN for missing observations.")
    if np.isinf(w[WEATHER_COLS].to_numpy()).any():
        raise ValueError("Infinite weather value.")
    if holidays["date"].isna().any():
        raise ValueError("Missing holiday date.")
    if nbrs[["zone", "neighbor"]].isna().any().any() or nbrs.duplicated(["zone", "neighbor"]).any():
        raise ValueError("Invalid or duplicate neighbor pairs.")
    if (nbrs["zone"] == nbrs["neighbor"]).any():
        raise ValueError("A zone cannot be its own neighbor.")
    if not set(nbrs["zone"]).issubset(zone_ids) or not set(nbrs["neighbor"]).issubset(zone_ids):
        raise ValueError("Neighbor list contains zones absent from the panel.")
    if zone_lookup is not None:
        if zone_lookup["LocationID"].duplicated().any():
            raise ValueError("Duplicate zone lookup keys.")
        joined = panel[["zone", "borough"]].drop_duplicates().merge(
            zone_lookup[["LocationID", "Borough"]], left_on="zone", right_on="LocationID", how="left"
        )
        if joined["Borough"].isna().any() or (joined["borough"] != joined["Borough"]).any():
            raise ValueError("Zone lookup and panel boroughs disagree.")
    return panel, zone_ids, hours

def lag(X, k):
    if k < 1:
        raise ValueError("A demand lag must be positive.")
    out = np.full(X.shape, np.nan, dtype=np.float32)
    if k < X.shape[1]:
        out[:, k:] = X[:, :-k]
    return out

def window_mean(X, w, end_lag=1):
    # A window is valid only if every required historical observation is valid.
    if w < 1 or end_lag < 1:
        raise ValueError("Window width and ending lag must be positive.")
    good = np.isfinite(X)
    sums = np.pad(np.cumsum(np.where(good, X, 0), axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    counts = np.pad(np.cumsum(good, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    t = np.arange(X.shape[1])
    hi = t - end_lag + 1
    lo = hi - w
    positions = np.flatnonzero(lo >= 0)
    out = np.full(X.shape, np.nan, dtype=np.float32)
    count = counts[:, hi[positions]] - counts[:, lo[positions]]
    values = (sums[:, hi[positions]] - sums[:, lo[positions]]) / w
    out[:, positions] = np.where(count == w, values, np.nan)
    return out

def build_features(panel, weather, holidays, nbrs, services, warmup_hours=672, weather_lag_hours=1, zone_lookup=None):
    if warmup_hours < 672 or weather_lag_hours < 1:
        raise ValueError("Warmup must be at least 672 hours and weather lag at least one hour.")
    panel, zone_ids, hours = validate_inputs(panel, weather, holidays, nbrs, services, zone_lookup)
    Z, T = len(zone_ids), len(hours)
    valid_hour = local_hour_validity(hours)
    idx = {z: i for i, z in enumerate(zone_ids)}
    neighbor_rows = {
        idx[z]: np.array([idx[n] for n in group["neighbor"]], dtype=int)
        for z, group in nbrs.groupby("zone")
    }
    def grid(col):
        values = panel[col].to_numpy(dtype=np.float32).reshape(Z, T).copy()
        values[:, ~valid_hour] = np.nan
        return values
    def neighbor_mean(values):
        result = np.zeros_like(values)
        for i, indices in neighbor_rows.items():
            result[i] = values[indices].mean(axis=0)
        return result
    feats = {}
    for s in services:
        P, D = grid(f"{s}_pickups"), grid(f"{s}_dropoffs")
        feats[f"{s}_pickups"] = P
        feats[f"y_{s}"] = np.log1p(P)
        for k in (1, 2, 3, 24, 168):
            feats[f"{s}_lag{k}"] = lag(P, k)
        for width in (3, 24, 168):
            feats[f"{s}_roll{width}"] = window_mean(P, width)
        feats[f"{s}_samehour_4wk"] = sum(lag(P, k) for k in (168, 336, 504, 672)) / 4
        feats[f"{s}_trend3"] = feats[f"{s}_roll3"] - window_mean(P, 3, end_lag=4)
        feats[f"{s}_nbr_lag1"] = neighbor_mean(feats[f"{s}_lag1"])
        feats[f"{s}_nbr_roll3"] = neighbor_mean(feats[f"{s}_roll3"])
        feats[f"{s}_drop_lag1"] = lag(D, 1)
        feats[f"{s}_drop_sum3"] = window_mean(D, 3) * 3
        # Both location and hour refer to completed trips, not pickup cohorts.
        completed_mean = grid(f"{s}_completed_avg_dur_min")
        completed_n = grid(f"{s}_completed_n_dur")
        if np.any(completed_n[np.isfinite(completed_n)] < 0):
            raise ValueError("Negative completed-trip weights.")
        weight = np.where(np.isfinite(completed_mean), completed_n, 0)
        numerator = np.nansum(np.nan_to_num(completed_mean) * weight, axis=0)
        denominator = np.nansum(weight, axis=0)
        city = np.divide(numerator, denominator, out=np.full(T, np.nan), where=denominator > 0)
        city = pd.Series(city).ffill().to_numpy(dtype=np.float32)  # previous values only
        city_lag1 = np.r_[np.float32(np.nan), city[:-1]]
        local_lag1 = lag(completed_mean, 1)
        feats[f"{s}_dur_lag1"] = np.where(np.isnan(local_lag1), city_lag1[None, :], local_lag1)
        feats[f"{s}_city_dur_lag1"] = np.broadcast_to(city_lag1, (Z, T))

    cal = pd.DataFrame({"hour": hours})
    cal["hour_of_day"] = hours.hour
    cal["day_of_week"] = hours.dayofweek
    cal["month"] = hours.month
    cal["is_weekend"] = (hours.dayofweek >= 5).astype(np.int8)
    cal["is_holiday"] = hours.normalize().isin(pd.DatetimeIndex(holidays["date"]).normalize()).astype(np.int8)
    weather_history = weather.set_index("hour").reindex(hours)[WEATHER_COLS].copy()
    weather_history.loc[~valid_hour, :] = np.nan
    weather_history = weather_history.shift(weather_lag_hours)
    for c in WEATHER_COLS:
        cal[c] = weather_history[c].to_numpy(dtype=np.float32)
    cal["is_raining"] = (cal["precip_mm_prev_hour"] > 0.1).astype(np.int8)
    cal["precip_3h"] = cal["precip_mm_prev_hour"].rolling(3, min_periods=3).sum().astype(np.float32)

    # Exclude warmup, invalid target hours, and every row with invalid required history.
    usable = valid_hour & (np.arange(T) >= warmup_hours)
    usable &= cal[WEATHER_COLS + ["precip_3h"]].notna().all(axis=1).to_numpy()
    valid_rows = np.broadcast_to(usable, (Z, T)).copy()
    for values in feats.values():
        valid_rows &= np.isfinite(values)
    keep = valid_rows.reshape(-1)
    selected = np.flatnonzero(keep)
    zi, ti = selected // T, selected % T
    out = pd.DataFrame({
        "zone": zone_ids[zi].astype(np.int16),
        "borough": pd.Categorical(panel["borough"].to_numpy()[selected]),
        "hour": hours.to_numpy()[ti]
    })
    for c in cal.columns.drop("hour"):
        out[c] = cal[c].to_numpy()[ti]
    for name, values in feats.items():
        out[name] = values[zi, ti]
    after_warmup = Z * max(T - warmup_hours, 0)
    details = {
        "raw_rows": len(panel), "zones": Z, "raw_hours": T,
        "start": str(hours[0]), "end": str(hours[-1]),
        "warmup_hours": warmup_hours,
        "rows_after_warmup_before_time_filter": after_warmup,
        "invalid_local_hours": [str(t) for t in hours[~valid_hour]],
        "rows_excluded_for_invalid_target_or_history": after_warmup - len(out),
        "output_rows": len(out), "output_columns": len(out.columns),
        "weather_lag_hours": weather_lag_hours,
        "timezone": LOCAL_TIMEZONE,
        "timestamp_policy": "Naive local-clock grid; exclude DST-ambiguous/nonexistent hours and all required histories touching them.",
        "duration_features": "Previous-hour completed-trip means by destination zone; city mean weighted by completed-trip count; forward fallback only.",
        "weather_provenance": "NOAA Central Park observed weather; prior-hour reports assumed accessible by next hour; exact live latency unverified.",
        "raw_trip_provenance": "01_data_preparation.ipynb and data_prep_manifest.json record source URLs, hashes, months, and filter rules.",
        "holiday_policy": "Actual and observed US federal holiday dates; additional events not encoded.",
        "neighbor_policy": "50-foot buffered adjacency plus 3-nearest-centroid fallback for isolated zones; equal weights."
    }
    return out, details

features, manifest = build_features(
    panel, weather, holidays, nbrs, SERVICES,
    WARMUP_HOURS, WEATHER_LAG_HOURS, zones
)
print(f"Features: {len(features):,} rows x {features.shape[1]} columns")
print(f"Range: {features.hour.min()} to {features.hour.max()}")
print("Excluded missing/unsafe-history rows after warmup:", f"{manifest['rows_excluded_for_invalid_target_or_history']:,}")
print("Invalid local hours:", manifest["invalid_local_hours"])
features = features.loc[(features.hour >= STUDY_START) & (features.hour < STUDY_END)].reset_index(drop=True)
manifest["rows_before_study_filter"] = manifest["output_rows"]
manifest["output_rows"] = len(features)
manifest["study_start"] = str(STUDY_START)
manifest["study_end_exclusive"] = str(STUDY_END)
manifest["preparation_manifest"] = "nyc_taxi_data_v2/data_prep_manifest.json"
print("Study-only targets:", len(features), "rows; completed-trip duration features enabled.")
display(features.head())


# %%
def spot_check(features, panel, weather, holidays, nbrs, services, weather_lag_hours=1, n=200, seed=0):
    p = panel.set_index(["zone", "hour"]).sort_index()
    w = weather.set_index("hour")
    neighbors = nbrs.groupby("zone")["neighbor"].apply(list).to_dict()
    holiday_dates = set(pd.DatetimeIndex(holidays["date"]).normalize())
    city_completed = {}
    for service in services:
        m = panel[f"{service}_completed_avg_dur_min"]
        count = panel[f"{service}_completed_n_dur"].where(m.notna(), 0)
        numerator = (m.fillna(0) * count).groupby(panel.hour).sum()
        denominator = count.groupby(panel.hour).sum()
        city_completed[service] = (numerator / denominator.replace(0, np.nan)).ffill()
    bad = []
    for _, row in features.sample(min(n, len(features)), random_state=seed).iterrows():
        z, t = row["zone"], row["hour"]
        expected = {
            "hour_of_day": t.hour, "day_of_week": t.dayofweek, "month": t.month,
            "is_weekend": int(t.dayofweek >= 5), "is_holiday": int(t.normalize() in holiday_dates)
        }
        weather_time = t - pd.Timedelta(hours=weather_lag_hours)
        for c in WEATHER_COLS:
            expected[c] = w.at[weather_time, c]
        expected["is_raining"] = int(expected["precip_mm_prev_hour"] > 0.1)
        expected["precip_3h"] = sum(w.at[weather_time - pd.Timedelta(hours=k), "precip_mm_prev_hour"] for k in range(3))
        for s in services:
            def at(k, suffix="pickups", zone=z):
                return p.at[(zone, t - pd.Timedelta(hours=k)), f"{s}_{suffix}"]
            def mean(ks):
                return np.mean([at(k) for k in ks])
            current = p.at[(z, t), f"{s}_pickups"]
            expected[f"{s}_pickups"] = current
            expected[f"y_{s}"] = np.log1p(current)
            for k in (1, 2, 3, 24, 168):
                expected[f"{s}_lag{k}"] = at(k)
            for width in (3, 24, 168):
                expected[f"{s}_roll{width}"] = mean(range(1, width + 1))
            expected[f"{s}_samehour_4wk"] = mean((168, 336, 504, 672))
            expected[f"{s}_trend3"] = mean((1, 2, 3)) - mean((4, 5, 6))
            ns = neighbors.get(z, [])
            expected[f"{s}_nbr_lag1"] = np.mean([at(1, zone=m) for m in ns]) if ns else 0.0
            expected[f"{s}_nbr_roll3"] = np.mean([at(k, zone=m) for m in ns for k in (1, 2, 3)]) if ns else 0.0
            expected[f"{s}_drop_lag1"] = at(1, "dropoffs")
            expected[f"{s}_drop_sum3"] = sum(at(k, "dropoffs") for k in (1, 2, 3))
            prev = t - pd.Timedelta(hours=1)
            local_duration = p.at[(z, prev), f"{s}_completed_avg_dur_min"]
            city_duration = city_completed[s].get(prev, np.nan)
            expected[f"{s}_dur_lag1"] = city_duration if pd.isna(local_duration) else local_duration
            expected[f"{s}_city_dur_lag1"] = city_duration
        for name, value in expected.items():
            if not np.isclose(row[name], value, rtol=1e-4, atol=1e-4, equal_nan=False):
                bad.append((int(z), str(t), name, float(row[name]), float(value)))
    return bad

bad = spot_check(features, panel, weather, holidays, nbrs, SERVICES, WEATHER_LAG_HOURS)
if bad:
    raise AssertionError(f"Feature calculation mismatches: {bad[:10]}")
print("PASS: all sampled features match independent calculations.")

# Small complete panel for a causal-dependence check; no full-table copy is needed.
hours_for_check = pd.DatetimeIndex(panel.hour.unique()).sort_values()[:800]
check_panel = panel[panel.hour.isin(hours_for_check)].copy()
check_weather = weather[weather.hour.isin(hours_for_check)].copy()
cutoff = hours_for_check[750]
base, _ = build_features(check_panel, check_weather, holidays, nbrs, SERVICES, WARMUP_HOURS, WEATHER_LAG_HOURS)
future = check_panel.hour >= cutoff
for s in SERVICES:
    for suffix in ("pickups", "dropoffs", "completed_n_dur", "completed_avg_dur_min"):
        check_panel.loc[future, f"{s}_{suffix}"] += 10000
check_weather.loc[check_weather.hour >= cutoff, WEATHER_COLS] += 100
changed, _ = build_features(check_panel, check_weather, holidays, nbrs, SERVICES, WARMUP_HOURS, WEATHER_LAG_HOURS)
targets = [c for s in SERVICES for c in (f"{s}_pickups", f"y_{s}")]
comparison_cols = [c for c in base.columns if c not in targets]
pd.testing.assert_frame_equal(
    base.loc[base.hour <= cutoff, comparison_cols].reset_index(drop=True),
    changed.loc[changed.hour <= cutoff, comparison_cols].reset_index(drop=True)
)
print("PASS: changing inputs at/after the cutoff does not change features at/before it.")
del check_panel, check_weather, base, changed


# %%
if features.isna().any().any():
    raise AssertionError("Output must not contain missing values.")
if features.duplicated(["zone", "hour"]).any():
    raise AssertionError("Duplicate output keys.")
print("PASS: no missing values or duplicate output keys.")
print("Boroughs:", sorted(features.borough.astype(str).unique()))
print("EWR is retained as a separate category, not treated as an NYC borough.")
print("Monthly output coverage:")
display(features.groupby(features.hour.dt.to_period("M")).agg(rows=("zone", "size"), hours=("hour", "nunique")))
print("Per-service zones with zero training-period pickups (review before modeling):")
for s in SERVICES:
    totals = features.loc[features.hour < "2024-01-01"].groupby("zone")[f"{s}_pickups"].sum()
    print(s, totals[totals == 0].index.tolist())


# %%
import sys
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from model_input_policy import input_policy_metadata, valid_model_rows, cyclic_month_values

# Deterministic calendar encoding shared by all model families; no target data.
features[["month_sin", "month_cos"]] = cyclic_month_values(features["month"])
SHARED = [
    "zone", "borough", "hour_of_day", "day_of_week", "month_sin", "month_cos", "is_weekend", "is_holiday",
    "temp_c", "wind_kmh", "precip_mm_prev_hour", "is_raining", "precip_3h"
]
SERVICE_SUFFIXES = [
    "lag1", "lag2", "lag3", "lag24", "lag168", "roll3", "roll24", "roll168",
    "samehour_4wk", "trend3", "nbr_lag1", "nbr_roll3", "drop_lag1", "drop_sum3", "dur_lag1", "city_dur_lag1"
]
def service_cols(s):
    return [f"{s}_{suffix}" for suffix in SERVICE_SUFFIXES]
feature_sets = {}
for s in SERVICES:
    feature_sets[f"{s}_base"] = SHARED + service_cols(s)
    for other in SERVICES:
        if other != s:
            feature_sets[f"{s}_plus_{other}"] = SHARED + service_cols(s) + service_cols(other)
feature_sets["targets"] = {s: f"y_{s}" for s in SERVICES}
for name, columns in feature_sets.items():
    if name == "targets":
        continue
    if len(columns) != len(set(columns)) or set(columns) - set(features.columns):
        raise AssertionError(f"Invalid feature list: {name}")
    if set(columns) & set(targets):
        raise AssertionError(f"Unsafe feature selected: {name}")
manifest["feature_counts"] = {k: len(v) for k, v in feature_sets.items() if k != "targets"}
# Shared, target/feature-set-specific validity flags for ALL model families.
# Keep the original rows: FHVHV-only history is not damaged by Yellow's anomaly.
quality_flags = {}
for key, columns in feature_sets.items():
    if key == "targets":
        continue
    service = key.split("_", 1)[0]
    flag = f"valid_{key}"
    features[flag] = valid_model_rows(features.hour, service, columns)
    if features[flag].dtype != bool:
        raise AssertionError(f"Invalid quality-flag dtype: {flag}")
    quality_flags[key] = flag
manifest["model_input_policy"] = input_policy_metadata()
manifest["quality_flags"] = quality_flags
manifest["month_encoding"] = {"columns": ["month_sin", "month_cos"], "period": 12, "offset": 1, "uses_target": False}
manifest["valid_rows_by_feature_set"] = {
    key: int(features[flag].sum()) for key, flag in quality_flags.items()
}
manifest["output_columns"] = len(features.columns)
manifest["checks"] = {
    "sampled_feature_recomputation": "passed",
    "current_and_future_input_perturbation": "passed",
    "output_missing_values": 0,
    "output_duplicate_keys": 0,
    "shared_quality_flags": "passed"
}
paths = {
    "features.parquet": OUTPUT_DIR / ".features.tmp.parquet",
    "feature_sets.json": OUTPUT_DIR / ".feature_sets.tmp.json",
    "feature_manifest.json": OUTPUT_DIR / ".feature_manifest.tmp.json"
}
features.to_parquet(paths["features.parquet"], index=False, compression="zstd")
paths["feature_sets.json"].write_text(json.dumps(feature_sets, indent=2), encoding="utf-8")
paths["feature_manifest.json"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
for name, temporary in paths.items():
    os.replace(temporary, OUTPUT_DIR / name)
print("Saved:", OUTPUT_DIR / "features.parquet")
print("Saved:", OUTPUT_DIR / "feature_sets.json")
print("Saved:", OUTPUT_DIR / "feature_manifest.json")
print(f"Parquet size: {(OUTPUT_DIR / 'features.parquet').stat().st_size / 1e6:.1f} MB")
print("Feature counts:", manifest["feature_counts"])

print("Valid rows by feature set:", manifest["valid_rows_by_feature_set"])
