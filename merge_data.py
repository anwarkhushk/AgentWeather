import pandas as pd
import numpy as np


def merge_hourly(aqi_df, weather_df, uv_df, current_hour_karachi):
    """Align raw observations and compute the same features for live runs and backfill."""
    aqi_df, weather_df, uv_df = (frame.copy() for frame in (aqi_df, weather_df, uv_df))
    # 2. Convert timestamps to datetime
    aqi_df["timestamp"] = pd.to_datetime(aqi_df["timestamp"])
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"])
    uv_df["timestamp"] = pd.to_datetime(uv_df["timestamp"])

    # 3. Check duplicate timestamps
    print("Duplicate AQI:", aqi_df["timestamp"].duplicated().sum())
    print("Duplicate Weather:", weather_df["timestamp"].duplicated().sum())
    print("Duplicate UV:", uv_df["timestamp"].duplicated().sum())

    # Bound all input to the selected Karachi hour.


    for label, frame in (("AQI", aqi_df), ("Weather", weather_df), ("UV", uv_df)):
        future_rows = int((frame["timestamp"] > current_hour_karachi).sum())
        if future_rows > 0:
            print(
                f"Warning: Excluding {future_rows} future-dated {label} row(s) beyond {current_hour_karachi}"
            )

    aqi_df = aqi_df[aqi_df["timestamp"] <= current_hour_karachi]
    weather_df = weather_df[weather_df["timestamp"] <= current_hour_karachi]
    uv_df = uv_df[uv_df["timestamp"] <= current_hour_karachi]

    # Set timestamps as indexes and deduplicate
    aqi_df = aqi_df.drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp").sort_index()
    weather_df = weather_df.drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp").sort_index()
    uv_df = uv_df.drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp").sort_index()

    if aqi_df.empty or weather_df.empty or uv_df.empty:
        raise RuntimeError(
            f"One or more input datasets have no valid rows at or before {current_hour_karachi}."
        )

    # 5. Find common time range strictly bounded by current Karachi hour
    start_time = max(
        aqi_df.index.min(),
        weather_df.index.min(),
        uv_df.index.min(),
    )

    end_time = min(
        aqi_df.index.max(),
        weather_df.index.max(),
        uv_df.index.max(),
        current_hour_karachi,
    )

    if end_time < start_time:
        raise RuntimeError(
            f"No overlapping timestamp range at or before {current_hour_karachi}: "
            f"start={start_time}, end={end_time}"
        )

    print("\nCommon time range:", start_time, "to", end_time)

    # 6. Create hourly timestamps
    hourly_index = pd.date_range(
        start=start_time,
        end=end_time,
        freq="h",
    )

    if len(hourly_index) < 24:
        raise RuntimeError(
            f"Merged hourly window has only {len(hourly_index)} row(s); at least 24 contiguous hours required."
        )

    # 7. Align AQI and UV data
    aqi_aligned = aqi_df.reindex(hourly_index)
    uv_aligned = uv_df.reindex(hourly_index)

    # 8. Align weather data
    weather_aligned = weather_df.reindex(
        weather_df.index.union(hourly_index)
    ).sort_index()

    # 9. Interpolate continuous numerical weather features
    numeric_columns = [
        "temperature",
        "humidity",
        "pressure",
        "wind_speed",
        "rain_probability"
    ]

    weather_aligned[numeric_columns] = (
        weather_aligned[numeric_columns]
        .interpolate(
            method="time",
            limit=2,
            limit_area="inside"
        )
    )

    # 10. Circular interpolation for wind direction
    radians = np.deg2rad(weather_aligned["wind_direction"])

    sin_values = pd.Series(
        np.sin(radians),
        index=weather_aligned.index
    )

    cos_values = pd.Series(
        np.cos(radians),
        index=weather_aligned.index
    )

    sin_values = sin_values.interpolate(
        method="time",
        limit=2,
        limit_area="inside"
    )

    cos_values = cos_values.interpolate(
        method="time",
        limit=2,
        limit_area="inside"
    )

    weather_aligned["wind_direction"] = (
        np.rad2deg(np.arctan2(sin_values, cos_values)) % 360
    )

    # 11. Handle precipitation and weather description
    weather_aligned["precipitation"] = (
        weather_aligned["precipitation"].ffill(limit=2)
    )

    weather_aligned["weather"] = (
        weather_aligned["weather"].ffill(limit=2)
    )

    # 12. Keep only required hourly timestamps
    weather_aligned = weather_aligned.reindex(hourly_index)

    # 13. Merge all three datasets
    merged_df = (
        aqi_aligned
        .join(weather_aligned)
        .join(uv_aligned)
    )

    # 14. Reset timestamp index
    merged_df = merged_df.reset_index()
    merged_df = merged_df.rename(columns={"index": "timestamp"})

    # 15. Extract time-based features
    merged_df["hour"] = merged_df["timestamp"].dt.hour
    merged_df["day"] = merged_df["timestamp"].dt.day
    merged_df["month"] = merged_df["timestamp"].dt.month

    # 16. Calculate rate of change
    merged_df["aqi_rate_change"] = merged_df["us_aqi"].diff()
    merged_df["pm25_rate_change"] = merged_df["pm2_5"].diff()
    merged_df["temperature_rate_change"] = merged_df["temperature"].diff()

    # 17. Calculate 3-hour rolling averages
    merged_df["aqi_rolling_mean_3h"] = (
        merged_df["us_aqi"].rolling(window=3).mean()
    )

    merged_df["pm25_rolling_mean_3h"] = (
        merged_df["pm2_5"].rolling(window=3).mean()
    )

    merged_df["temperature_rolling_mean_3h"] = (
        merged_df["temperature"].rolling(window=3).mean()
    )

    # 17b. Enforce exact weather_features v2 schema dtypes and column order
    if (merged_df["timestamp"] > current_hour_karachi).any():
        raise RuntimeError("Future-dated rows detected in merged_df; refusing to save.")

    # Ensure bigint columns match weather_features v2 (us_aqi, hour, day, month)
    if merged_df["us_aqi"].isna().any():
        raise RuntimeError("Missing us_aqi values after hourly alignment; refusing to save.")
    merged_df["us_aqi"] = pd.to_numeric(merged_df["us_aqi"], errors="raise").astype("int64")
    merged_df["hour"] = merged_df["hour"].astype("int64")
    merged_df["day"] = merged_df["day"].astype("int64")
    merged_df["month"] = merged_df["month"].astype("int64")

    # Ensure double columns match weather_features v2 even when weather_data.csv is 1-hourly
    double_columns = [
        "pm2_5",
        "pm10",
        "temperature",
        "humidity",
        "pressure",
        "wind_speed",
        "precipitation",
        "rain_probability",
        "wind_direction",
        "uv_index",
        "aqi_rate_change",
        "pm25_rate_change",
        "temperature_rate_change",
        "aqi_rolling_mean_3h",
        "pm25_rolling_mean_3h",
        "temperature_rolling_mean_3h",
    ]
    for col in double_columns:
        merged_df[col] = pd.to_numeric(merged_df[col], errors="coerce").astype("float64")

    merged_df["weather"] = merged_df["weather"].fillna("clear sky").astype(str)

    ordered_columns = [
        "timestamp",
        "us_aqi",
        "pm2_5",
        "pm10",
        "temperature",
        "humidity",
        "pressure",
        "wind_speed",
        "weather",
        "precipitation",
        "rain_probability",
        "wind_direction",
        "uv_index",
        "hour",
        "day",
        "month",
        "aqi_rate_change",
        "pm25_rate_change",
        "temperature_rate_change",
        "aqi_rolling_mean_3h",
        "pm25_rolling_mean_3h",
        "temperature_rolling_mean_3h",
    ]
    merged_df = merged_df[ordered_columns]

    # 18. Validate merged dataset
    print("\nTotal merged records:", len(merged_df))
    print("Current Karachi hour ceiling:", current_hour_karachi)
    print("\nColumns:", merged_df.columns.tolist())

    print("\nMerged Dataset Preview:")
    print(merged_df.head(10))

    print("\nMissing Values:")
    print(merged_df.isnull().sum())

    print("\nDuplicate timestamps:",
        merged_df["timestamp"].duplicated().sum())
    return merged_df


def main():
    cutoff = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")
    merged = merge_hourly(
        pd.read_csv("aqi_data.csv"),
        pd.read_csv("weather_data.csv"),
        pd.read_csv("uv_data.csv"),
        cutoff,
    )
    merged.to_csv("merged_data.csv", index=False)
    print("Saved merged_data.csv")


if __name__ == "__main__":
    main()
