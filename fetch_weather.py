
import os
import sys
import time
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

API_KEY = os.getenv("OPENWEATHER_API_KEY", "").strip()

# Karachi location
latitude = 24.8607
longitude = 67.0011

# Sources:
# 1. Open-Meteo past-hour NWP analysis (`past_days=3, forecast_days=1`, truncated <= current hour)
#    for the trailing hourly meteorological context window (wind speed in m/s to preserve
#    raw_weather v2 / weather_features v2 / OpenWeather units).
# 2. OpenWeather Current Weather API (`/data/2.5/weather`, units=metric) to anchor the
#    current-hour row with genuine real-time station weather measurements.
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPENWEATHER_CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (5, 10)
MIN_REQUIRED_HOURS = 24

# Complete WMO weather code mapping to OpenWeather-compatible lowercase descriptions
WMO_WEATHER_DESCRIPTIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "scattered clouds",
    3: "overcast clouds",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "heavy rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def fetch_json_with_retry(endpoint: str, query_params: dict, label: str) -> dict:
    last_exc = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(endpoint, params=query_params, timeout=30)
            print(f"[{label}] Status Code:", response.status_code)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_exc = exc
            if attempt < MAX_ATTEMPTS:
                wait_s = BACKOFF_SECONDS[attempt - 1]
                print(
                    f"[{label}] Attempt {attempt}/{MAX_ATTEMPTS} failed ({exc}); retrying in {wait_s}s...",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
    raise RuntimeError(f"[{label}] Failed after {MAX_ATTEMPTS} attempts: {last_exc}")


def map_wmo_code(code) -> str:
    try:
        if pd.isna(code):
            return "clear sky"
        return WMO_WEATHER_DESCRIPTIONS.get(int(round(float(code))), "partly cloudy")
    except (TypeError, ValueError):
        return "partly cloudy"


if not API_KEY:
    raise RuntimeError("OPENWEATHER_API_KEY is required for current station weather anchoring.")

# Strict current-hour ceiling in Asia/Karachi (timezone-naive)
current_hour_karachi = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")

# 1. Fetch past-72h hourly NWP analysis from Open-Meteo (wind_speed_unit='ms' matches OpenWeather)
om_params = {
    "latitude": latitude,
    "longitude": longitude,
    "hourly": (
        "temperature_2m,relative_humidity_2m,pressure_msl,"
        "wind_speed_10m,wind_direction_10m,precipitation,"
        "precipitation_probability,weather_code"
    ),
    "wind_speed_unit": "ms",
    "timezone": "Asia/Karachi",
    "past_days": 3,
    "forecast_days": 1,
}
om_data = fetch_json_with_retry(OPEN_METEO_URL, om_params, "open-meteo-analysis")
hourly = om_data.get("hourly") or {}
times = hourly.get("time") or []
if not times:
    raise RuntimeError("Open-Meteo weather endpoint returned no hourly timestamps.")

df = pd.DataFrame(
    {
        "timestamp": pd.to_datetime(times, errors="coerce"),
        "temperature": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
        "humidity": pd.to_numeric(hourly.get("relative_humidity_2m"), errors="coerce"),
        "pressure": pd.to_numeric(hourly.get("pressure_msl"), errors="coerce"),
        "wind_speed": pd.to_numeric(hourly.get("wind_speed_10m"), errors="coerce"),
        "weather": [map_wmo_code(c) for c in (hourly.get("weather_code") or [0] * len(times))],
        "precipitation": pd.to_numeric(hourly.get("precipitation"), errors="coerce"),
        "rain_probability": pd.to_numeric(
            hourly.get("precipitation_probability"), errors="coerce"
        ),
        "wind_direction": pd.to_numeric(hourly.get("wind_direction_10m"), errors="coerce"),
    }
)

df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

future_count = int((df["timestamp"] > current_hour_karachi).sum())
df = df[df["timestamp"] <= current_hour_karachi].reset_index(drop=True)

if df.empty:
    raise RuntimeError(
        f"No weather records remain at or before current Karachi hour ({current_hour_karachi})."
    )

# 2. Fetch genuine current station observation from OpenWeather /data/2.5/weather
ow_params = {
    "lat": latitude,
    "lon": longitude,
    "appid": API_KEY,
    "units": "metric",
}
ow_data = fetch_json_with_retry(OPENWEATHER_CURRENT_URL, ow_params, "openweather-current")

print("\nLocation Information:")
print("City:", ow_data.get("name", "Karachi"))
print("Country:", (ow_data.get("sys") or {}).get("country", "PK"))
print("Coordinates:", ow_data.get("coord", {"lat": latitude, "lon": longitude}))

obs_ts_utc = pd.to_datetime(ow_data["dt"], unit="s", utc=True)
obs_ts_karachi = obs_ts_utc.tz_convert("Asia/Karachi").tz_localize(None)
obs_hour = min(obs_ts_karachi.floor("h"), current_hour_karachi)

# OpenWeather current endpoint has no forecast pop field; retain Open-Meteo model probability for that hour
existing_match = df.loc[df["timestamp"] == obs_hour, "rain_probability"]
if not existing_match.empty and pd.notna(existing_match.iloc[-1]):
    obs_rain_prob = float(existing_match.iloc[-1])
else:
    obs_rain_prob = 0.0

existing_wind_deg = df.loc[df["timestamp"] == obs_hour, "wind_direction"]
fallback_wind_deg = (
    float(existing_wind_deg.iloc[-1])
    if (not existing_wind_deg.empty and pd.notna(existing_wind_deg.iloc[-1]))
    else 0.0
)

rain_obj = ow_data.get("rain") or {}
obs_precip = float(rain_obj.get("1h", rain_obj.get("3h", 0.0) / 3.0 if "3h" in rain_obj else 0.0))

current_record = {
    "timestamp": obs_hour,
    "temperature": float(ow_data["main"]["temp"]),
    "humidity": float(ow_data["main"]["humidity"]),
    "pressure": float(ow_data["main"]["pressure"]),
    "wind_speed": float(ow_data["wind"]["speed"]),
    "weather": str((ow_data.get("weather") or [{}])[0].get("description") or "clear sky"),
    "precipitation": obs_precip,
    "rain_probability": obs_rain_prob,
    "wind_direction": float((ow_data.get("wind") or {}).get("deg", fallback_wind_deg)),
}

# Overwrite/anchor the matching current-hour row with the real-time station observation
df = df[df["timestamp"] != obs_hour]
df = pd.concat([df, pd.DataFrame([current_record])], ignore_index=True)
df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
df = df[df["timestamp"] <= current_hour_karachi].reset_index(drop=True)

# Validate completeness (trim trailing incomplete rows if any; refuse internal missing values)
numeric_cols = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "precipitation",
    "rain_probability",
    "wind_direction",
]
df["precipitation"] = df["precipitation"].fillna(0.0)
df["rain_probability"] = df["rain_probability"].fillna(0.0)
df["weather"] = df["weather"].fillna("clear sky").astype(str)

invalid = df[numeric_cols].isna().any(axis=1)
valid_positions = np.flatnonzero((~invalid).to_numpy())
if len(valid_positions) == 0:
    raise RuntimeError("No complete weather records available at or before current Karachi hour.")

last_valid = int(valid_positions[-1])
if invalid.iloc[: last_valid + 1].any():
    bad_rows = df.index[invalid.iloc[: last_valid + 1]].tolist()
    raise RuntimeError(f"Internal missing weather values at rows {bad_rows}; refusing to save.")

df = df.iloc[: last_valid + 1].copy()

if len(df) < MIN_REQUIRED_HOURS:
    raise RuntimeError(
        f"Only {len(df)} valid weather hourly records available; at least {MIN_REQUIRED_HOURS} required."
    )

# Enforce exact weather_data.csv dtypes:
#   double: temperature, wind_speed, precipitation (preserves fractional mm for merge_data.py & weather_features v2)
#   bigint: humidity, pressure, rain_probability, wind_direction
#   string: weather
# Note: Locked Hopsworks raw_weather v2 bigint cast for precipitation is isolated inside upload_to_hopworks.py.
df["temperature"] = df["temperature"].astype("float64")
df["humidity"] = np.rint(df["humidity"]).astype("int64")
df["pressure"] = np.rint(df["pressure"]).astype("int64")
df["wind_speed"] = df["wind_speed"].astype("float64")
df["weather"] = df["weather"].astype(str)
df["precipitation"] = df["precipitation"].clip(lower=0.0).astype("float64")
df["rain_probability"] = np.rint(df["rain_probability"]).clip(lower=0, upper=100).astype("int64")
df["wind_direction"] = (np.rint(df["wind_direction"]).astype("int64") % 360).astype("int64")

# Preserve exact column order matching raw_weather v2 and weather_data.csv
ordered_columns = [
    "timestamp",
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "weather",
    "precipitation",
    "rain_probability",
    "wind_direction",
]
df = df[ordered_columns]

print(
    f"\nProvenance: OpenWeather current station observation (observed={obs_ts_karachi}, anchored_hour={obs_hour}) "
    f"+ Open-Meteo past-hour NWP analysis (ceiling={current_hour_karachi}, future_rows_excluded={future_count})"
)
print("Total records:", len(df))
print("Time range:", df["timestamp"].iloc[0], "to", df["timestamp"].iloc[-1])

# Save DataFrame into CSV
df.to_csv("weather_data.csv", index=False)

print("\nWeather data saved successfully!")
print("File: weather_data.csv")
print("\nDataFrame Preview:")
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())
