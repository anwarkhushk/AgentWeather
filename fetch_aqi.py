
import sys
import time
import numpy as np
import pandas as pd
import requests

# Karachi coordinates
latitude = 24.8607
longitude = 67.0011

# Open-Meteo Air Quality API endpoint (CAMS atmospheric analysis/reanalysis proxy)
url = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Fetch past 72 hours + current day only (never ingest future forecast hours)
params = {
    "latitude": latitude,
    "longitude": longitude,
    "hourly": "us_aqi,pm2_5,pm10",
    "timezone": "Asia/Karachi",
    "past_days": 3,
    "forecast_days": 1,
}

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (5, 10)
MIN_REQUIRED_HOURS = 24


def fetch_json_with_retry(endpoint: str, query_params: dict) -> dict:
    last_exc = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(endpoint, params=query_params, timeout=30)
            print("Status Code:", response.status_code)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_exc = exc
            if attempt < MAX_ATTEMPTS:
                wait_s = BACKOFF_SECONDS[attempt - 1]
                print(
                    f"[fetch_aqi] Attempt {attempt}/{MAX_ATTEMPTS} failed ({exc}); retrying in {wait_s}s...",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
    raise RuntimeError(f"Failed to fetch AQI data after {MAX_ATTEMPTS} attempts: {last_exc}")


data = fetch_json_with_retry(url, params)
hourly = data.get("hourly") or {}
times = hourly.get("time") or []

if not times:
    raise RuntimeError("Open-Meteo Air Quality API returned no hourly timestamps.")

# Strict current-hour ceiling in Asia/Karachi (timezone-naive)
current_hour_karachi = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")

df = pd.DataFrame(
    {
        "timestamp": pd.to_datetime(times, errors="coerce"),
        "us_aqi": hourly.get("us_aqi"),
        "pm2_5": hourly.get("pm2_5"),
        "pm10": hourly.get("pm10"),
    }
)

# Drop invalid timestamps, sort chronologically, deduplicate, and exclude future-dated hours
df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

future_count = int((df["timestamp"] > current_hour_karachi).sum())
df = df[df["timestamp"] <= current_hour_karachi].reset_index(drop=True)

if df.empty:
    raise RuntimeError(
        f"No AQI records remain at or before current Karachi hour ({current_hour_karachi})."
    )

# Trim trailing incomplete rows only; refuse internal gaps
required = ["us_aqi", "pm2_5", "pm10"]
invalid = df[required].isna().any(axis=1)
valid_positions = np.flatnonzero((~invalid).to_numpy())
if len(valid_positions) == 0:
    raise RuntimeError("No complete AQI records available at or before current Karachi hour.")

last_valid = int(valid_positions[-1])
if invalid.iloc[: last_valid + 1].any():
    bad_rows = df.index[invalid.iloc[: last_valid + 1]].tolist()
    raise RuntimeError(f"Internal missing AQI values at rows {bad_rows}; refusing to save.")

trailing_removed = len(df) - last_valid - 1
df = df.iloc[: last_valid + 1].copy()

if len(df) < MIN_REQUIRED_HOURS:
    raise RuntimeError(
        f"Only {len(df)} valid AQI hourly records available; at least {MIN_REQUIRED_HOURS} required."
    )

# Enforce exact raw_aqi v2 types: us_aqi int64 (bigint), pm2_5/pm10 float64 (double)
for col in required:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[col].isna().any() or not np.isfinite(df[col].to_numpy()).all():
        raise RuntimeError(f"Non-numeric or non-finite values found in {col}.")

aqi_vals = df["us_aqi"].to_numpy()
if not np.equal(np.mod(aqi_vals, 1), 0).all():
    raise RuntimeError("Fractional us_aqi values found; refusing to round.")

df["us_aqi"] = df["us_aqi"].astype("int64")
df["pm2_5"] = df["pm2_5"].astype("float64")
df["pm10"] = df["pm10"].astype("float64")

# Preserve original ISO minute timestamp format & exact column order
df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M")
df = df[["timestamp", "us_aqi", "pm2_5", "pm10"]]

print(
    f"\nProvenance: Open-Meteo CAMS atmospheric analysis estimate "
    f"(ceiling={current_hour_karachi}, future_rows_excluded={future_count}, "
    f"trailing_incomplete_removed={trailing_removed})"
)
print("Total records:", len(df))
print("Time range:", df["timestamp"].iloc[0], "to", df["timestamp"].iloc[-1])

# Save DataFrame into CSV
df.to_csv("aqi_data.csv", index=False)

print("\nAQI data saved successfully!")
print("File: aqi_data.csv")
print("\nDataFrame Preview:")
print(df.head())
