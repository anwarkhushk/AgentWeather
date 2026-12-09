from typing import Any
import numpy as np
import pandas as pd

from phase4.config import (
    AQI_LSTM_FEATURES,
    LSTM_SEQUENCE_LENGTH,
    MULTIMETRIC_19_FEATURES,
    WEATHER_SARIMAX_FEATURES,
)

# Conversion factor from Phase 1 live wind_speed (m/s) to Phase 2/3 training wind_speed_10m (km/h)
MS_TO_KMH = 3.6

# Strict UTC cutoff separating pre-fix 5-day-forecast Hudi commits (last pre-fix commit was
# 2026-12-07T21:54:24Z) from corrected post-fix ingestion commits.
POST_FIX_INGESTION_CUTOFF_UTC = pd.Timestamp("2026-12-09T15:00:00Z")

# Each corrected Phase 1 ingestion fetches past_days=3 (at least 72 trailing hours up to floor("h")).
POST_FIX_REFRESH_WINDOW_HOURS = 72
MIN_POST_FIX_COMMIT_ROWS = 24

# Column aliases from Phase 1 live pipeline (merged_data.csv / weather_features v2)
# to Phase 2/3 historical training column names.
PHASE1_TO_TRAINING_COLUMN_MAP = {
    "temperature": "temperature_2m",
    "humidity": "relative_humidity_2m",
    "pressure": "pressure_msl",
    "wind_speed": "wind_speed_10m",
    "wind_direction": "wind_direction_10m",
}

REQUIRED_BASE_OBSERVATION_COLUMNS = [
    "timestamp",
    "us_aqi",
    "pm2_5",
    "pm10",
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "uv_index",
]


def degrees_to_compass(degrees: float) -> str:
    """Convert circular degrees [0, 360) to 16-point compass direction."""
    directions = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    ]
    idx = int(round((degrees % 360.0) / 22.5)) % 16
    return directions[idx]


def transform_live_features_in_memory(
    raw_df: pd.DataFrame,
    reference_medians: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Transform Phase 1 live feature records (e.g. from Hopsworks `weather_features` v2
    or `merged_data.csv`) in memory into the exact feature schemas required by all
    Phase 3 trained models without modifying any Phase 1-3 files.
    """
    if raw_df is None or len(raw_df) == 0:
        raise ValueError("Input live feature DataFrame cannot be empty.")

    df = raw_df.copy()

    # 1. Harmonize Phase 1 column names to Phase 2/3 training names in memory.
    #    Convert live Phase 1 wind_speed (m/s) -> wind_speed_10m (km/h) ONLY when
    #    wind_speed_10m is absent, preventing accidental double conversion on data
    #    already expressed in km/h (e.g., Phase 2/3 datasets or re-transformed frames).
    for src_col, dst_col in PHASE1_TO_TRAINING_COLUMN_MAP.items():
        if dst_col not in df.columns and src_col in df.columns:
            if src_col == "wind_speed" and dst_col == "wind_speed_10m":
                df[dst_col] = pd.to_numeric(df[src_col], errors="coerce") * MS_TO_KMH
            else:
                df[dst_col] = df[src_col]

    if "timestamp" not in df.columns:
        raise ValueError("Live feature DataFrame is missing required 'timestamp' column.")

    # Normalize timestamps to timezone-naive Asia/Karachi and sort chronologically
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    df["timestamp"] = ts
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Reconstruct wind_direction_10m if only wind_direction_sin/cos were provided
    if (
        "wind_direction_10m" not in df.columns
        and "wind_direction_sin" in df.columns
        and "wind_direction_cos" in df.columns
    ):
        df["wind_direction_10m"] = (
            np.rad2deg(
                np.arctan2(df["wind_direction_sin"], df["wind_direction_cos"])
            )
            % 360.0
        )

    missing_base = [
        c for c in REQUIRED_BASE_OBSERVATION_COLUMNS if c not in df.columns
    ]
    if missing_base:
        raise ValueError(
            f"Live feature DataFrame is missing required base observation columns: {missing_base}"
        )

    # 2. Time-based and cyclical features matching Phase 2/3 feature engineering
    df["hour"] = df["timestamp"].dt.hour.astype(float)
    df["day_of_week"] = df["timestamp"].dt.dayofweek.astype(float)
    df["month"] = df["timestamp"].dt.month.astype(float)

    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)

    # 3. Wind direction cyclical encoding
    radians = np.deg2rad(pd.to_numeric(df["wind_direction_10m"], errors="coerce"))
    df["wind_direction_sin"] = np.sin(radians)
    df["wind_direction_cos"] = np.cos(radians)

    # 4. AQI lag and rolling average features (required by AQI models)
    us_aqi_series = pd.to_numeric(df["us_aqi"], errors="coerce")
    earliest_aqi = float(us_aqi_series.dropna().iloc[0]) if not us_aqi_series.dropna().empty else 0.0
    for lag in (1, 3, 6, 12, 24, 48, 168):
        col_name = f"aqi_lag_{lag}"
        if col_name not in df.columns:
            shifted = us_aqi_series.shift(lag)
            if shifted.isna().all():
                shifted = pd.Series(earliest_aqi, index=df.index, dtype=float)
            df[col_name] = shifted

    for window in (3, 6, 24, 168):
        col_name = f"aqi_rolling_mean_{window}h"
        if col_name not in df.columns:
            df[col_name] = us_aqi_series.rolling(window=window, min_periods=1).mean()

    # 5. Impute edge/initial NaNs consistently (e.g. lag_24 on early rows of a 103-row window)
    numeric_cols = [
        c for c in df.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(df[c])
    ]
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    df[numeric_cols] = df[numeric_cols].ffill().bfill()

    if reference_medians:
        for col, med_val in reference_medians.items():
            if col in df.columns:
                df[col] = df[col].fillna(float(med_val))

    for col in numeric_cols:
        if df[col].isna().any():
            non_na = df[col].dropna()
            fill_val = 0.0 if non_na.empty else float(non_na.median())
            df[col] = df[col].fillna(fill_val)

    return df


def validate_model_feature_schemas(transformed_df: pd.DataFrame) -> dict[str, bool]:
    """
    Verify that the transformed DataFrame satisfies the exact column schemas
    and sequence length required by all Phase 3 models.
    """
    checks = {
        "aqi_lstm_features_present": all(
            c in transformed_df.columns for c in AQI_LSTM_FEATURES
        ),
        "weather_sarimax_features_present": all(
            c in transformed_df.columns for c in WEATHER_SARIMAX_FEATURES
        ),
        "multimetric_19_features_present": all(
            c in transformed_df.columns for c in MULTIMETRIC_19_FEATURES
        ),
        "has_minimum_lstm_sequence_length": len(transformed_df) >= LSTM_SEQUENCE_LENGTH,
        "no_missing_required_features": (
            transformed_df[
                sorted(
                    set(
                        AQI_LSTM_FEATURES
                        + WEATHER_SARIMAX_FEATURES
                        + MULTIMETRIC_19_FEATURES
                    )
                )
            ]
            .isna()
            .sum()
            .sum()
            == 0
        ),
    }
    return checks


def extract_hudi_commit_provenance(
    feature_group: Any,
    post_fix_cutoff_utc: pd.Timestamp = POST_FIX_INGESTION_CUTOFF_UTC,
    refresh_window_hours: int = POST_FIX_REFRESH_WINDOW_HOURS,
    min_commit_rows: int = MIN_POST_FIX_COMMIT_ROWS,
) -> dict[str, Any]:
    """
    Read-only extraction of Hopsworks Hudi commit provenance for `weather_features` v2.

    Distinguishes legacy pre-fix commits (`committedOn <= post_fix_cutoff_utc`) from
    verified post-fix commits (`committedOn > post_fix_cutoff_utc` with >= 24 written rows)
    and computes the refreshed hourly intervals `[c.floor('h') - 72h, c.floor('h')]`.
    Never silently treats unavailable commit metadata as verified.
    """
    provenance: dict[str, Any] = {
        "commit_metadata_verified": False,
        "error": None,
        "post_fix_cutoff_utc": post_fix_cutoff_utc.isoformat(),
        "post_fix_commit_count": 0,
        "legacy_commit_count": 0,
        "partial_post_fix_commit_count": 0,
        "latest_any_commit_karachi": None,
        "latest_post_fix_commit_karachi": None,
        "latest_post_fix_ceiling_karachi": None,
        "post_fix_windows_karachi": [],
    }
    try:
        commit_details = feature_group.commit_details()
    except Exception as exc:
        provenance["error"] = f"{type(exc).__name__}: {exc}"
        return provenance

    if not isinstance(commit_details, dict) or not commit_details:
        provenance["error"] = "Hopsworks commit_details() returned empty or non-dict metadata."
        return provenance

    all_commits_khi: list[pd.Timestamp] = []
    post_fix_commits_khi: list[pd.Timestamp] = []
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    for details in commit_details.values():
        if not isinstance(details, dict):
            continue
        committed_on = str(details.get("committedOn") or "").strip()
        if len(committed_on) < 14 or not committed_on[:14].isdigit():
            continue
        utc_ts = pd.to_datetime(committed_on[:14], format="%Y%m%d%H%M%S", utc=True)
        khi_ts = utc_ts.tz_convert("Asia/Karachi").tz_localize(None)
        all_commits_khi.append(khi_ts)

        if utc_ts <= post_fix_cutoff_utc:
            provenance["legacy_commit_count"] += 1
            continue

        # Verify commit wrote a full refresh window (ignore tiny partial/corrupted commits)
        has_row_counts = ("rowsInserted" in details) or ("rowsUpdated" in details)
        rows_written = int(details.get("rowsInserted") or 0) + int(details.get("rowsUpdated") or 0)
        if has_row_counts and rows_written < min_commit_rows:
            provenance["partial_post_fix_commit_count"] += 1
            continue

        post_fix_commits_khi.append(khi_ts)
        c_floor = khi_ts.floor("h")
        windows.append((c_floor - pd.Timedelta(hours=int(refresh_window_hours)), c_floor))

    if not all_commits_khi:
        provenance["error"] = "No valid committedOn timestamps found in Hopsworks commit_details()."
        return provenance

    provenance["commit_metadata_verified"] = True
    provenance["latest_any_commit_karachi"] = max(all_commits_khi).isoformat()
    provenance["post_fix_commit_count"] = len(post_fix_commits_khi)

    if post_fix_commits_khi:
        latest_pf = max(post_fix_commits_khi)
        provenance["latest_post_fix_commit_karachi"] = latest_pf.isoformat()
        provenance["latest_post_fix_ceiling_karachi"] = latest_pf.floor("h").isoformat()
        provenance["post_fix_windows_karachi"] = [
            (w_start.isoformat(), w_end.isoformat()) for w_start, w_end in sorted(windows)
        ]

    return provenance


def filter_verified_reference_rows(
    df: pd.DataFrame,
    as_of_karachi: pd.Timestamp,
    commit_provenance: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Apply consistent temporal and provenance eligibility rules across ForecastAgent
    and DriftAgent:
    - Strictly excludes future rows (`timestamp > as_of_karachi.floor('h')`).
    - When `commit_provenance` is provided (remote Hopsworks mode):
      * Refuses all rows if `commit_metadata_verified` is False (no silent unsafe fallback).
      * Refuses all rows if `post_fix_commit_count == 0` (legacy pre-fix data only).
      * Admits ONLY rows with `timestamp <= min(as_of_floor, latest_post_fix_commit.floor('h'))`
        that fall inside a verified post-fix commit refresh window `[c_floor - 72h, c_floor]`.
    """
    as_of_floor = pd.to_datetime(as_of_karachi)
    if as_of_floor.tzinfo is not None:
        as_of_floor = as_of_floor.tz_convert("Asia/Karachi").tz_localize(None)
    as_of_floor = as_of_floor.floor("h")

    audit: dict[str, Any] = {
        "as_of_karachi": as_of_floor.isoformat(),
        "effective_ceiling_karachi": as_of_floor.isoformat(),
        "commit_metadata_verified": None,
        "post_fix_commit_count": None,
        "legacy_commit_count": None,
        "excluded_future_rows": 0,
        "excluded_post_commit_legacy_rows": 0,
        "excluded_pre_fix_legacy_rows": 0,
        "rejection_reason": None,
    }

    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame(columns=df.columns if df is not None else []), audit

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Karachi").dt.tz_localize(None)

    valid_ts_mask = ts.notna()
    future_mask = valid_ts_mask & (ts > as_of_floor)
    audit["excluded_future_rows"] = int(future_mask.sum())

    if commit_provenance is None:
        eligible_mask = valid_ts_mask & (ts <= as_of_floor)
        return df.loc[eligible_mask].copy().reset_index(drop=True), audit

    verified = bool(commit_provenance.get("commit_metadata_verified"))
    pf_count = int(commit_provenance.get("post_fix_commit_count") or 0)
    leg_count = int(commit_provenance.get("legacy_commit_count") or 0)
    audit["commit_metadata_verified"] = verified
    audit["post_fix_commit_count"] = pf_count
    audit["legacy_commit_count"] = leg_count

    if not verified:
        audit["rejection_reason"] = "commit_metadata_unavailable"
        audit["excluded_pre_fix_legacy_rows"] = int((valid_ts_mask & (ts <= as_of_floor)).sum())
        return df.iloc[0:0].copy(), audit

    windows_raw = commit_provenance.get("post_fix_windows_karachi") or []
    latest_pf_str = commit_provenance.get("latest_post_fix_ceiling_karachi")
    if pf_count == 0 or not windows_raw or not latest_pf_str:
        audit["rejection_reason"] = "no_post_fix_ingestion_commits"
        audit["excluded_pre_fix_legacy_rows"] = int((valid_ts_mask & (ts <= as_of_floor)).sum())
        return df.iloc[0:0].copy(), audit

    commit_floor = pd.to_datetime(latest_pf_str).floor("h")
    effective_ceiling = min(as_of_floor, commit_floor)
    audit["effective_ceiling_karachi"] = effective_ceiling.isoformat()

    in_any_window = pd.Series(False, index=df.index)
    for w_start_raw, w_end_raw in windows_raw:
        w_start = pd.to_datetime(w_start_raw)
        w_end = pd.to_datetime(w_end_raw)
        in_any_window = in_any_window | ((ts >= w_start) & (ts <= w_end))

    post_commit_mask = valid_ts_mask & (ts <= as_of_floor) & (ts > effective_ceiling)
    pre_fix_mask = valid_ts_mask & (ts <= effective_ceiling) & (~in_any_window)
    eligible_mask = valid_ts_mask & (ts <= effective_ceiling) & in_any_window

    audit["excluded_post_commit_legacy_rows"] = int(post_commit_mask.sum())
    audit["excluded_pre_fix_legacy_rows"] = int(pre_fix_mask.sum())

    return df.loc[eligible_mask].copy().reset_index(drop=True), audit
