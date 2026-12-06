"""Model-layer policies; preserve the shared preparation and feature artifacts.

The fixed Yellow interval is a documented source-coverage anomaly, supported by
the independent raw-file audit. It is not detected/tuned using test outcomes.
Other model owners should reuse this filter to obtain comparable input rows.
"""
import numpy as np
import pandas as pd

POLICY_VERSION = "v4_shared_quality_flags_cyclic_month"
YELLOW_GAP_START = pd.Timestamp("2023-09-21 13:00")
YELLOW_GAP_END = pd.Timestamp("2023-09-25 00:00")  # exclusive
COUNT_SUFFIXES = {
    "lag1", "lag2", "lag3", "lag24", "lag168", "roll3", "roll24", "roll168",
    "samehour_4wk", "nbr_lag1", "nbr_roll3", "drop_lag1", "drop_sum3",
}


def cyclic_month_values(month):
    """Return sine/cosine calendar features; no fitting or target data needed."""
    values = np.asarray(month, dtype=np.float64)
    if (values.ndim != 1 or not np.isfinite(values).all()
            or (values < 1).any() or (values > 12).any()
            or (values != np.floor(values)).any()):
        raise ValueError("Month must be a one-dimensional array of integers from 1 to 12.")
    angle = 2 * np.pi * (values - 1) / 12
    return np.column_stack([np.sin(angle), np.cos(angle)])


def transform_linear_numeric(frame):
    """Log count predictors, log-ratio trend; leave weather/duration unchanged.

    This is a deterministic pointwise transform: no fit on held-out data.
    The subsequent StandardScaler is fitted separately inside each fold.
    """
    out = frame.astype(np.float64).copy()
    for service in ("yellow", "fhvhv", "green"):
        trend, rolling = f"{service}_trend3", f"{service}_roll3"
        if trend in frame:
            if rolling not in frame:
                raise ValueError(f"{trend} requires {rolling} for log-ratio conversion.")
            current = frame[rolling].to_numpy(dtype=float)
            previous = current - frame[trend].to_numpy(dtype=float)
            if (current < 0).any() or (previous < -1e-4).any():
                raise ValueError("Invalid current/previous rolling demand.")
            out[trend] = np.log1p(current) - np.log1p(np.maximum(previous, 0))
        for suffix in COUNT_SUFFIXES:
            name = f"{service}_{suffix}"
            if name in frame:
                if (frame[name] < 0).any():
                    raise ValueError(f"Negative count predictor: {name}")
                out[name] = np.log1p(frame[name].astype(float))
    return out


def valid_model_rows(hours, service, columns):
    """Exclude affected Yellow targets and exact input-history dependencies.

    Returns one boolean per row. Counts are NOT imputed/replaced with zero.
    Weather, holidays, and independent FHVHV base features remain untouched.
    """
    times = pd.DatetimeIndex(hours)
    valid = np.ones(len(times), dtype=bool)

    def affected(lag):
        history = times - pd.Timedelta(hours=lag)
        return (history >= YELLOW_GAP_START) & (history < YELLOW_GAP_END)

    if service == "yellow":
        valid &= ~affected(0)
    lags = set()
    for name in columns:
        if not name.startswith("yellow_"):
            continue
        suffix = name[len("yellow_"):]
        if suffix.startswith("lag") and suffix[3:].isdigit():
            lags.add(int(suffix[3:]))
        elif suffix.startswith("roll") and suffix[4:].isdigit():
            lags.update(range(1, int(suffix[4:]) + 1))
        elif suffix == "samehour_4wk":
            lags.update((168, 336, 504, 672))
        elif suffix == "trend3":
            lags.update(range(1, 7))
        elif suffix in {"nbr_lag1", "drop_lag1", "dur_lag1", "city_dur_lag1"}:
            lags.add(1)
        elif suffix in {"nbr_roll3", "drop_sum3"}:
            lags.update((1, 2, 3))
        else:
            raise ValueError(f"Unrecognized Yellow predictor dependency: {name}")
    # MASE also depends on observed demand 168 calendar hours earlier.
    if service == "yellow":
        lags.add(168)
    for lag in sorted(lags):
        valid &= ~affected(lag)
    return valid


def input_policy_metadata():
    return {
        "version": POLICY_VERSION,
        "linear_numeric": "log1p count history; trend = log1p(recent3mean)-log1p(previous3mean); weather/duration unchanged",
        "month": "Shared predictors month_sin=sin(2*pi*(month-1)/12), month_cos=cos(2*pi*(month-1)/12). Raw month retained for analysis, not one-hot encoded. Deterministic calendar values; scaling fits on training only.",
        "yellow_source_anomaly": {"start_inclusive": str(YELLOW_GAP_START),
                                  "end_exclusive": str(YELLOW_GAP_END),
                                  "handling": "Exclude target and all affected actual history dependencies; do not impute."},
    }
