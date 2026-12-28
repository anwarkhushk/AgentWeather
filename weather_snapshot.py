"""Shared validation of public hourly fallback records. All naive times are Karachi."""
import math
import pandas as pd

ZONE = "Asia/Karachi"
METRICS = {"AQI", "Temperature", "Humidity", "Wind speed", "Wind direction",
           "Precipitation", "Rain probability", "UV"}


def utc(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(ZONE)
    return stamp.tz_convert("UTC")


def validate(state):
    origin = utc(state["feature_timestamp"])
    target = origin + pd.Timedelta(hours=24)
    if origin != origin.floor("h") or utc(state["target_timestamp"]) != target:
        raise ValueError("Invalid forecast timestamps")
    if set(state["forecasts"]) != METRICS or not state["run_id"]:
        raise ValueError("Incomplete forecast")
    for metric, row in state["forecasts"].items():
        if (row["run_id"] != state["run_id"] or row["metric"] != metric
                or utc(row["feature_timestamp"]) != origin or utc(row["target_timestamp"]) != target
                or not math.isfinite(float(row["forecast_value"]))):
            raise ValueError("Invalid forecast entry")
    nodes = state["node_statuses"]
    if (any(nodes.get(k) != "SUCCESS" for k in ("forecast_agent", "alert_agent", "drift_agent"))
            or nodes.get("weather_report_agent") not in ("SUCCESS", "SKIPPED_HOURLY_NO_NEW_ALERT")
            or state.get("errors")):
        raise ValueError("Incomplete agent checkpoint")
    return origin
