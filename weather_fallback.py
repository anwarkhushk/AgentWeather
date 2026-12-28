"""Quota-only fallback for the existing locked hourly job. No alternate scheduler."""
import base64
import gzip
import json
import os
from pathlib import Path
import subprocess

import pandas as pd

from weather_snapshot import ZONE, utc, validate
from materialization import FrozenQuota, _frozen_quota
from phase4.ledger_store import LedgerStore

REF = "refs/heads/weather-live"


def git(*args, data=None):
    return subprocess.check_output(["git", *args], input=data, timeout=90).strip()


def scratch():
    return Path(os.environ["RUNNER_TEMP"]) / "weather-snapshot.json"


def fetch_snapshot():
    # Read the authoritative branch under the existing Actions concurrency lock.
    # A failed fetch must never be treated as a missing checkpoint.
    head = git("ls-remote", "--refs", "origin", REF)
    previous = {}
    if head:
        sha = head.split()[0].decode()
        git("fetch", "--no-tags", "--depth=1", "origin", REF)
        if git("rev-parse", "FETCH_HEAD").decode() != sha:
            raise RuntimeError("Concurrent weather publication")
        previous = json.loads(git("show", sha + ":live.json"))
        validate(previous["state"])
        previous["parent"] = sha
    scratch().write_text(json.dumps(previous))
    return previous


def fallback_decision(snapshot, hour, mode):
    origin = validate(snapshot["state"])
    if origin > hour:
        raise ValueError("Future fallback origin")
    if origin == hour:
        print("Fallback already completed", hour)
        return "skip"
    if (mode == "daily" and snapshot.get("bulletin_day") == hour.date().isoformat()
            and os.getenv("INPUT_RUN_TYPE", "auto") != "daily"):
        return "hourly"
    return mode


def ingest():
    import hopsworks
    from ingest_features import ingest_live
    from upload_to_hopworks import main as upload

    hour = utc(os.environ["EXPECTED_FORECAST_HOUR"])
    project = hopsworks.login(engine="python")
    job = project.get_jobs_api().get_job("raw_aqi_2_offline_fg_materialization")
    latest = max(job.get_executions(), key=lambda x: x.submission_time)
    # Recheck the primary on a new UTC day or when another writer succeeds.
    frozen = (latest.state == "FAILED" and utc(latest.submission_time).date() == hour.date()
              and _frozen_quota(latest))
    ingest_live(False)
    inputs(hour)
    if not frozen:
        try:
            upload()
        except FrozenQuota:
            frozen = True
    storage = "fallback" if frozen else "primary"
    print("Hourly storage:", storage, "previous raw AQI execution:", latest.id)
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print("storage=" + storage, file=out)


def inputs(hour):
    frame = pd.read_csv("merged_data.csv", parse_dates=["timestamp"])
    expected = pd.date_range(end=hour.tz_convert(ZONE).tz_localize(None), periods=24, freq="h")
    if not pd.DatetimeIndex(frame.timestamp.tail(24)).equals(expected) or frame.timestamp.duplicated().any():
        raise ValueError("Missing, duplicate or stale API observations")
    return frame


class HourlyStore(LedgerStore):
    def read_remote_shared_state(self):
        primary = super().read_remote_shared_state()
        prior = self.snapshot.get("state")
        if prior and (not primary or utc(prior["feature_timestamp"]) > utc(primary["feature_timestamp"])):
            return prior
        return primary


def prepare_agents(storage):
    fallback = storage == "fallback"
    store = HourlyStore(storage_dir=Path(os.environ["RUNNER_TEMP"]) / "hourly-state",
                        enable_remote_writes=not fallback)
    store.snapshot = json.loads(scratch().read_text())
    store.fallback_history = store.snapshot.get("history", [])
    frame = inputs(utc(os.environ["EXPECTED_FORECAST_HOUR"])) if fallback else None
    return store, frame


def public_snapshot(state, frame, previous):
    origin = validate(state)
    if origin != utc(os.environ["EXPECTED_FORECAST_HOUR"]):
        raise ValueError("Unlocked publication")
    if previous and validate(previous["state"]) >= origin:
        raise ValueError("Duplicate or regressing fallback origin")
    keys = ("run_id", "run_type", "run_timestamp", "feature_timestamp", "target_timestamp",
            "alerts", "new_alerts_triggered", "weather_report", "weather_report_source",
            "weather_report_generated", "drift_detected", "retrain_triggered", "node_statuses", "forecasts")
    public = {k: state[k] for k in keys}
    calls = [{k: row.get(k) for k in ("run_id", "agent_name", "status", "latency_ms", "timestamp", "model")}
             for row in state["agent_call_logs"]]
    for row in calls:
        if row["agent_name"] == "weather_report_agent":
            row["response"] = state["weather_report"]
    calls = (previous.get("calls", []) + calls)[-48:]
    history = previous.get("history", []) + list(state["forecasts"].values())
    day = previous.get("bulletin_day")
    if state["run_type"] == "daily" and state["weather_report_generated"]:
        day = origin.date().isoformat()
    return dict(state=public, bulletin_day=day, calls=calls, drift=(previous.get("drift", []) + state["drift_logs"])[-384:],
                history=history[-72 * 8:], observations=json.loads(frame.tail(73).to_json(
                    orient="records", date_format="iso")), workflow_run=os.environ["GITHUB_RUN_ID"])


def seal(state):
    # The dashboard never receives plaintext private checkpoints, prompts or raw errors.
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
               info=b"AgentWeather/checkpoint/v1").derive(os.environ["HOPSWORKS_API_KEY"].encode())
    return Fernet(base64.urlsafe_b64encode(key)).encrypt(gzip.compress(state))


def publish(store, frame):
    state = json.loads(store.shared_state_path.read_text())
    state["feature_source"] = "live_api_quota_fallback"
    snapshot = public_snapshot(state, frame, store.snapshot)
    public = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).encode()
    private = json.dumps(state).encode()
    for name in ("HOPSWORKS_API_KEY", "OPENWEATHER_API_KEY", "GROQ_API_KEY"):
        value = os.getenv(name)
        if value and value.encode() in public + private:
            raise ValueError("Refusing to publish credentials")
    tree = b""
    for name, data in [(b"live.json", public), (b"checkpoint.enc", seal(private))]:
        blob = git("hash-object", "-w", "--stdin", data=data)
        tree += b"100644 blob " + blob + b"\t" + name + b"\n"
    root = git("mktree", data=tree).decode()
    parent = ["-p", store.snapshot["parent"]] if store.snapshot else []
    commit = git("-c", "user.name=github-actions[bot]", "-c",
                 "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                 "commit-tree", root, *parent, "-m", "Forecast " + state["feature_timestamp"]).decode()
    git("push", "origin", commit + ":" + REF)
    if git("ls-remote", "--refs", "origin", REF).split()[0].decode() != commit:
        raise RuntimeError("Could not verify published snapshot")
    print("Verified fallback publication", commit, "24 inputs, 8 forecasts", state["run_id"])


if __name__ == "__main__":
    ingest()
