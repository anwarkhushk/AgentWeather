
import sys
import time
import numpy as np
import pandas as pd
import requests

# Karachi coordinates
LATITUDE = 24.8607
LONGITUDE = 67.0011

# Open-Meteo radiative model UV index endpoint (model-derived UV estimate; no ground UV sensor)
URL = "https://api.open-meteo.com/v1/forecast"

# Fetch past 72 hours + current day only (strictly truncate to current Karachi hour)
params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "hourly": "uv_index",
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
                    f"[fetch_uv] Attempt {attempt}/{MAX_ATTEMPTS} failed ({exc}); retrying in {wait_s}s...",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
    raise RuntimeError(f"Failed to fetch UV data after {MAX_ATTEMPTS} attempts: {last_exc}")


data = fetch_json_with_retry(URL, params)
hourly = data.get("hourly") or {}
times = hourly.get("time") or []

if not times:
    raise RuntimeError("Open-Meteo UV API returned no hourly timestamps.")

# Strict current-hour ceiling in Asia/Karachi (timezone-naive)
current_hour_karachi = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")

uv_df = pd.DataFrame(
    {
        "timestamp": pd.to_datetime(times, errors="coerce"),
        "uv_index": pd.to_numeric(hourly.get("uv_index"), errors="coerce"),
    }
)

uv_df = uv_df.dropna(subset=["timestamp"]).sort_values("timestamp")
uv_df = uv_df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

future_count = int((uv_df["timestamp"] > current_hour_karachi).sum())
uv_df = uv_df[uv_df["timestamp"] <= current_hour_karachi].reset_index(drop=True)

if uv_df.empty:
    raise RuntimeError(
        f"No UV records remain at or before current Karachi hour ({current_hour_karachi})."
    )

# Trim trailing incomplete rows only; refuse internal gaps
invalid = uv_df["uv_index"].isna()
valid_positions = np.flatnonzero((~invalid).to_numpy())
if len(valid_positions) == 0:
    raise RuntimeError("No complete UV records available at or before current Karachi hour.")

last_valid = int(valid_positions[-1])
if invalid.iloc[: last_valid + 1].any():
    bad_rows = uv_df.index[invalid.iloc[: last_valid + 1]].tolist()
    raise RuntimeError(f"Internal missing UV values at rows {bad_rows}; refusing to save.")

uv_df = uv_df.iloc[: last_valid + 1].copy()

if len(uv_df) < MIN_REQUIRED_HOURS:
    raise RuntimeError(
        f"Only {len(uv_df)} valid UV hourly records available; at least {MIN_REQUIRED_HOURS} required."
    )

uv_df["uv_index"] = uv_df["uv_index"].astype("float64")
uv_df = uv_df[["timestamp", "uv_index"]]

print(
    f"\nProvenance: Open-Meteo radiative model UV index estimate "
    f"(ceiling={current_hour_karachi}, future_rows_excluded={future_count})"
)
print("Total UV records:", len(uv_df))
print("Time range:", uv_df["timestamp"].iloc[0], "to", uv_df["timestamp"].iloc[-1])
print("\nFirst 5 records:")
print(uv_df.head())
print("\nMissing UV values:")
print(uv_df["uv_index"].isnull().sum())

# Save dataset
uv_df.to_csv("uv_data.csv", index=False)

print("\nUV data saved successfully!")
print("File: uv_data.csv")
