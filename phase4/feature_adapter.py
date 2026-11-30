import numpy as np
import pandas as pd

from phase4.config import (
    AQI_LSTM_FEATURES,
    LSTM_SEQUENCE_LENGTH,
    MULTIMETRIC_19_FEATURES,
    WEATHER_SARIMAX_FEATURES,
)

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

    # 1. Harmonize Phase 1 column names to Phase 2/3 training names in memory
    for src_col, dst_col in PHASE1_TO_TRAINING_COLUMN_MAP.items():
        if dst_col not in df.columns and src_col in df.columns:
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
