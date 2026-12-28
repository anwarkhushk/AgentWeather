"""Decide under the Actions ingestion lock, using UTC observation hours."""
import os

import pandas as pd

from forecast_ledger_state import STATE_FEATURE_GROUP, decode_checkpoint
from phase4.config import FORECAST_LEDGER_FG_NAME, FORECAST_LEDGER_FG_VERSION

from weather_snapshot import METRICS


def decide(fs, hour, requested="auto"):
    ledger = fs.get_feature_group(
        name=FORECAST_LEDGER_FG_NAME, version=FORECAST_LEDGER_FG_VERSION
    ).read()
    if ledger.empty:
        raise RuntimeError("Unexpected empty production ledger")
    origins = pd.to_datetime(ledger["feature_timestamp"], utc=True)
    if origins.isna().any() or origins.max() > hour:
        raise RuntimeError("Invalid or future forecast origin")
    current = ledger.loc[origins.eq(hour)]
    if current.empty and (requested in ("hourly", "daily") or hour.hour < 2):
        return requested if requested in ("hourly", "daily") else "hourly"

    name, version = STATE_FEATURE_GROUP
    states = fs.get_feature_group(name=name, version=version).read()
    if states.empty:
        raise RuntimeError("Unexpected empty production checkpoints")
    completed = states.loc[states["completed"].eq(True)]
    if not current.empty:
        ids = current["run_id"]
        targets = pd.to_datetime(current["target_timestamp"], utc=True)
        if (len(current) != len(METRICS) or set(current["metric"]) != METRICS
                or ids.isna().any() or ids.nunique() != 1
                or not targets.eq(hour + pd.Timedelta(hours=24)).all()
                or not completed["run_id"].eq(ids.iloc[0]).any()):
            raise RuntimeError(f"Partial or inconsistent forecast for {hour}. Refusing replay")
        print(f"Already completed {hour} in {ids.iloc[0]}. Skipping writes and agents.")
        return "skip"

    # A delayed schedule may arrive in any order. The first eligible run
    # starting with the 02 UTC observation carries the daily bulletin.
    today = ledger.loc[origins.ge(hour.normalize() + pd.Timedelta(hours=2)), "run_id"]
    for payload in completed.loc[completed["run_id"].isin(today), "checkpoint"]:
        state = decode_checkpoint(payload)
        if state.get("run_type") == "daily" and state.get("weather_report_generated"):
            return "hourly"
    return "daily"


def plan(fs, fallback=None):
    hour = pd.Timestamp.now(tz="UTC").floor("h")
    mode = decide(fs, hour, os.getenv("INPUT_RUN_TYPE") or "auto")
    if fallback:
        from weather_fallback import fallback_decision
        mode = fallback_decision(fallback, hour, mode)
    print(f"UTC observation hour {hour}, decision={mode}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print(f"mode={mode}", file=out)
        print(f"hour={hour.isoformat()}", file=out)


def record_delivery(state):
    """Report actual completion separately from the observation/forecast origin."""
    actual = pd.Timestamp.now(tz="UTC")
    stamp = pd.Timestamp(state["forecasts"]["AQI"]["feature_timestamp"])
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("Asia/Karachi")
    origin = stamp.tz_convert("UTC")
    timing = "on-time" if origin <= actual < origin + pd.Timedelta(hours=1) else "delayed"
    print(f"Forecast cycle {state['run_id']} origin={origin.isoformat()} "
          f"completed={actual.isoformat()} delivery={timing} event={os.getenv('GITHUB_EVENT_NAME')}")
