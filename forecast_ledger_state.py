import base64
import gzip
from io import StringIO
import json

import pandas as pd


STATE_FEATURE_GROUP = ("forecast_ledger_state", 1)
STATE_SOURCE = "hopsworks:forecast_ledger_state_v1"


def encode_checkpoint(snapshot):
    payload = json.dumps(snapshot, default=str, separators=(",", ":")).encode()
    return base64.b64encode(gzip.compress(payload, mtime=0)).decode("ascii")


def decode_checkpoint(payload, *, include_inputs=False):
    snapshot = json.loads(gzip.decompress(base64.b64decode(payload, validate=True)))
    if not isinstance(snapshot, dict):
        raise ValueError("Invalid forecast state checkpoint.")
    frame = snapshot.get("live_features_df")
    if include_inputs and isinstance(frame, dict):
        snapshot["live_features_df"] = pd.read_json(
            StringIO(json.dumps(frame)), orient="split", convert_dates=["timestamp"],
        )
    if not include_inputs:
        snapshot.pop("live_features_df", None)
    return snapshot


def latest_checkpoint(records, *, run_id=None, include_inputs=False):
    if records.empty:
        return {}
    if run_id is not None:
        candidates = records.loc[records["run_id"] == run_id]
    else:
        candidates = records.loc[records["completed"].eq(True)]
    if candidates.empty:
        return {}
    row = candidates.sort_values(["run_timestamp", "run_id"]).iloc[-1]
    snapshot = decode_checkpoint(row["checkpoint"], include_inputs=include_inputs)
    if snapshot.get("run_id") != row["run_id"]:
        raise ValueError("Forecast checkpoint does not match its run ID.")
    return {**snapshot, "state_source": STATE_SOURCE}


def alerts_from_report_prompt(prompt, run_id):
    # Older runs only recorded their active alerts in the weather-report prompt.
    _, marker, raw_alerts = str(prompt or "").rpartition("\nTriggered Alerts: ")
    if not marker:
        return None
    try:
        alerts = json.loads(raw_alerts)
    except json.JSONDecodeError:
        return None
    if isinstance(alerts, list) and all(
        isinstance(alert, dict) and alert.get("run_id") == run_id for alert in alerts
    ):
        return alerts
    return None
