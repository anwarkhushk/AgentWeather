import argparse
import os
from datetime import date, timedelta
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
import pandas as pd

from fetch_historical_data import APIS, fetch_historical_data
from merge_data import merge_hourly

ROOT = Path(__file__).resolve().parent
AUXILIARY_SOURCE = {
    "url": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "hourly": "uv_index,precipitation_probability",
    "output": "historical_auxiliary_data.csv",
}
WEATHER_COLUMNS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "pressure_msl": "pressure",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
}
AQI_COLUMNS = ["us_aqi", "pm2_5", "pm10"]
REQUIRED_FEATURES = {
    "timestamp", *AQI_COLUMNS, *WEATHER_COLUMNS.values(), "precipitation",
    "rain_probability", "uv_index",
}


def run_script(name, working_dir):
    subprocess.run([sys.executable, str(ROOT / name)], cwd=working_dir, check=True)


def read_csv(path):
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{path} contains no data")
    return frame


def normalize_aqi(frame):
    required = frame[AQI_COLUMNS].apply(pd.to_numeric, errors="raise")
    incomplete = required.isna().any(axis=1)
    complete_rows = np.flatnonzero(~incomplete.to_numpy())
    if not len(complete_rows):
        raise ValueError("AQI input contains no complete records")
    stop = complete_rows[-1] + 1
    if incomplete.iloc[:stop].any() or not np.isfinite(required.iloc[:stop].to_numpy()).all():
        raise ValueError("Invalid or missing AQI values inside the observation window")
    aqi = required["us_aqi"].iloc[:stop]
    if not aqi.mod(1).eq(0).all():
        raise ValueError("Fractional AQI values are incompatible with the Feature Store schema")
    result = frame.iloc[:stop].copy()
    result[AQI_COLUMNS] = required.iloc[:stop]
    result["us_aqi"] = aqi.astype("int64")
    print(f"Validated {stop} AQI rows. Excluded {len(frame) - stop} incomplete trailing rows.")
    return result


def fetch_live_uv(path):
    for attempt, delay in enumerate((15, 30, None), start=1):
        path.unlink(missing_ok=True)
        try:
            run_script("fetch_uv.py", path.parent)
            return read_csv(path)
        except (subprocess.CalledProcessError, OSError, ValueError) as exc:
            if delay is None:
                raise RuntimeError("Live UV fetch failed after three attempts") from exc
            print(f"UV fetch attempt {attempt} failed. Retrying in {delay}s.", flush=True)
            sleep(delay)


def construct_features(aqi, weather, uv, cutoff):
    features = merge_hourly(aqi, weather, uv, cutoff)
    missing = REQUIRED_FEATURES.difference(features.columns)
    if len(features) < 24 or missing:
        raise ValueError(f"Invalid feature batch: {len(features)} rows, missing {sorted(missing)}")
    return features


def ingest_live(publish):
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        weather_path, aqi_path, uv_path, merged_path = (
            workspace / name for name in ("weather_data.csv", "aqi_data.csv", "uv_data.csv", "merged_data.csv")
        )
        run_script("fetch_weather.py", workspace)
        weather = read_csv(weather_path)
        run_script("fetch_aqi.py", workspace)
        aqi = normalize_aqi(read_csv(aqi_path))
        aqi.to_csv(aqi_path, index=False)
        uv = fetch_live_uv(uv_path)
        cutoff = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")
        features = construct_features(aqi, weather, uv, cutoff)
        expected = os.getenv("EXPECTED_FORECAST_HOUR")
        if publish and expected:
            origin = pd.Timestamp(features["timestamp"].max()).tz_localize("Asia/Karachi").tz_convert("UTC")
            if origin != pd.Timestamp(expected):
                raise RuntimeError(f"Expected observation hour {expected}, received {origin}. Refusing upload")
        features.to_csv(merged_path, index=False)
        if publish:
            run_script("upload_to_hopworks.py", workspace)
        for path in (weather_path, aqi_path, uv_path, merged_path):
            copyfile(path, Path.cwd() / path.name)


def archive_inputs(first, last, fetch_archive):
    if not fetch_archive:
        return (
            read_csv(ROOT / APIS["aqi"]["output"]),
            read_csv(ROOT / APIS["weather"]["output"]),
            read_csv(ROOT / AUXILIARY_SOURCE["output"]),
        )
    with TemporaryDirectory() as directory:
        return tuple(
            fetch_historical_data(
                name, source, first.isoformat(), last.isoformat(), Path(directory) / source["output"],
            )
            for name, source in (
                ("aqi", APIS["aqi"]), ("weather", APIS["weather"]), ("auxiliary", AUXILIARY_SOURCE),
            )
        )


def select_archive_hours(frame, hours, source):
    frame = frame.assign(timestamp=pd.to_datetime(frame["timestamp"])).set_index("timestamp")
    span = frame.loc[frame.index.isin(hours)]
    if not span.index.is_unique or len(span) != len(hours):
        raise ValueError(f"{source} does not contain exactly one observation per requested hour")
    return span.reindex(hours).rename_axis("timestamp")


def ingest_backfill(first, last, output, fetch_archive=False):
    hours = pd.date_range(first, last + timedelta(days=1), freq="h", inclusive="left")
    if len(hours) <= 24:
        raise ValueError("Backfill requires at least two days for 24-hour-ahead labels")
    aqi, weather, aux = (
        select_archive_hours(frame, hours, name)
        for frame, name in zip(archive_inputs(first, last, fetch_archive), ("AQI", "weather", "UV"))
    )
    wind_rad = np.deg2rad(weather["wind_direction_10m"])
    actuals = pd.DataFrame({
        "target_aqi_24h": aqi["us_aqi"],
        "target_temperature_24h": weather["temperature_2m"],
        "target_humidity_24h": weather["relative_humidity_2m"],
        "target_precipitation_24h": weather["precipitation"],
        "target_rain_probability_24h": (weather["precipitation"] > 0.1).where(weather["precipitation"].notna()),
        "target_uv_24h": aux["uv_index"],
        "target_wind_speed_24h": weather["wind_speed_10m"],
        "target_wind_direction_sin_24h": np.sin(wind_rad),
        "target_wind_direction_cos_24h": np.cos(wind_rad),
    })
    weather = weather.rename(columns=WEATHER_COLUMNS)
    weather["wind_speed"] = weather["wind_speed"] / 3.6
    weather["rain_probability"] = aux["precipitation_probability"]
    weather["weather"] = "unknown"
    features = construct_features(
        normalize_aqi(aqi.reset_index()), weather.reset_index(),
        aux[["uv_index"]].reset_index(), hours[-1],
    ).set_index("timestamp")
    if not features.index.equals(hours):
        raise ValueError("Backfill features do not cover the complete requested span")

    # Join labels by exact time. Features may be imputed, but labels always come from the archive.
    actuals.index = actuals.index - pd.Timedelta(hours=24)
    labelled = features.join(actuals, validate="one_to_one")
    training = labelled.iloc[:-24].dropna(subset=actuals.columns)
    if training.empty:
        raise ValueError("Backfill did not yield any observations with complete future labels")

    output.mkdir(parents=True, exist_ok=True)
    features.to_csv(output / "backfill_features.csv")
    training.to_csv(output / "backfill_training.csv")
    labelled.iloc[-24:].to_csv(output / "backfill_forecast_only.csv")
    dropped = len(labelled) - 24 - len(training)
    print(f"Backfill: {len(features)} feature rows, {len(training)} training rows, 24 forecast-only rows, {dropped} incomplete label rows.")


def main():
    parser = argparse.ArgumentParser(description="Build Karachi features for live ingestion or a historical date range.")
    parser.add_argument("--publish", action="store_true", help="Publish the live batch to the existing Feature Store groups.")
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument("--output-dir", type=Path, help="Directory for historical feature and label exports.")
    parser.add_argument("--fetch-archive", action="store_true", help="Fetch historical sources instead of using the checked-in archive.")
    args = parser.parse_args()
    if args.start_date or args.end_date:
        if not (args.start_date and args.end_date and args.output_dir) or args.start_date > args.end_date:
            parser.error("Backfill requires an ordered start date and end date, plus an output directory.")
        if args.publish:
            parser.error("--publish is available for live ingestion only.")
        ingest_backfill(args.start_date, args.end_date, args.output_dir, args.fetch_archive)
    elif args.output_dir or args.fetch_archive:
        parser.error("Historical output and archive options require a date range.")
    else:
        ingest_live(args.publish)


if __name__ == "__main__":
    main()
