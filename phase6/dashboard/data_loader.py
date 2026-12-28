"""
Read-only data loading utilities for the AgentWeather Phase 6 Dashboard.

Design guarantees:
- Pure Python + Pandas + NumPy (no Streamlit import) so loaders can be tested
  independently and wrapped with appropriate Streamlit cache TTLs in `app.py`.
- Uses repository-relative paths resolved from `Path(__file__).resolve().parents[2]`.
- Never writes to disk, modifies Phase 1–5 files, triggers drift/retraining,
  or fabricates missing operational records.
- Gracefully handles missing, empty, or partially populated optional files.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = Path(__file__).resolve().parent

PHASE4_STORAGE_DIR = PROJECT_ROOT / "phase4_storage"
MULTIMETRIC_RESULTS_DIR = PROJECT_ROOT / "multimetric_results"
EDA_DIR = PROJECT_ROOT / "phase6" / "eda"
EXPLAINABILITY_DIR = PROJECT_ROOT / "phase6" / "explainability"
AQI_EXPLANATION_FILENAME = "aqi_registry_explanation.json"

# Canonical ordering of all 8 sub-targets across the 6 project brief metrics
METRIC_ORDER = [
    "AQI",
    "Temperature",
    "Humidity",
    "Precipitation",
    "Rain probability",
    "UV",
    "Wind speed",
    "Wind direction",
]

# Mapping from forecast metric key to live (merged_data.csv) and historical test columns
METRIC_COLUMN_MAP: dict[str, dict[str, Any]] = {
    "AQI": {
        "brief_metric": "Air Quality Index (AQI)",
        "live_col": "us_aqi",
        "hist_file": "testing_data.csv",
        "hist_col": "us_aqi",
        "hist_target_col": "target_aqi_24h",
        "unit": "US AQI",
        "live_unit": "US AQI",
        "hist_unit": "US AQI",
        "decimals": 1,
    },
    "Temperature": {
        "brief_metric": "Temperature",
        "live_col": "temperature",
        "hist_file": "multi_metric_testing_data.csv",
        "hist_col": "temperature_2m",
        "hist_target_col": "target_temperature_24h",
        "unit": "°C",
        "live_unit": "°C",
        "hist_unit": "°C",
        "decimals": 2,
    },
    "Humidity": {
        "brief_metric": "Humidity",
        "live_col": "humidity",
        "hist_file": "multi_metric_testing_data.csv",
        "hist_col": "relative_humidity_2m",
        "hist_target_col": "target_humidity_24h",
        "unit": "%",
        "live_unit": "%",
        "hist_unit": "%",
        "decimals": 1,
    },
    "Precipitation": {
        "brief_metric": "Precipitation (Amount)",
        "live_col": "precipitation",
        "hist_file": "multi_metric_testing_data.csv",
        "hist_col": "precipitation",
        "hist_target_col": "target_precipitation_24h",
        "unit": "mm",
        "live_unit": "mm",
        "hist_unit": "mm",
        "decimals": 2,
    },
    "Rain probability": {
        "brief_metric": "Precipitation (Rain Probability)",
        "live_col": "rain_probability",
        "hist_file": "multi_metric_testing_data.csv",
        "hist_col": None,
        "hist_target_col": "target_rain_probability_24h",
        "unit": "%",
        "live_unit": "probability",
        "hist_unit": "binary occurrence (0/1)",
        "decimals": 2,
    },
    "UV": {
        "brief_metric": "UV Index",
        "live_col": "uv_index",
        "hist_file": "multi_metric_testing_data.csv",
        "hist_col": "uv_index",
        "hist_target_col": "target_uv_24h",
        "unit": "UV Index",
        "live_unit": "UV Index",
        "hist_unit": "UV Index",
        "decimals": 2,
    },
    "Wind speed": {
        "brief_metric": "Wind (Speed)",
        "live_col": "wind_speed",
        "hist_file": "multi_metric_testing_data.csv",
        "hist_col": "wind_speed_10m",
        "hist_target_col": "target_wind_speed_24h",
        "unit": "m/s",
        "live_unit": "m/s (Station + NWP)",
        "hist_unit": "km/h (Open-Meteo archive)",
        "decimals": 2,
    },
    "Wind direction": {
        "brief_metric": "Wind (Direction)",
        "live_col": "wind_direction",
        "hist_file": "multi_metric_testing_data.csv",
        "hist_col": "wind_direction_10m",
        "hist_target_col": None,
        "unit": "°",
        "live_unit": "degrees",
        "hist_unit": "degrees",
        "decimals": 1,
    },
}


def degrees_to_compass(degrees: float | None) -> str:
    if degrees is None or not np.isfinite(degrees):
        return "Unavailable"
    directions = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    ]
    idx = int(round((float(degrees) % 360.0) / 22.5)) % 16
    return directions[idx]


def format_numeric(value: Any, decimals: int = 2, suffix: str = "") -> str:
    """Format numeric value while strictly distinguishing None/NaN ('Unavailable') from 0.0."""
    if value is None:
        return "Unavailable"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "Unavailable"
    if not np.isfinite(num):
        return "Unavailable"
    return f"{num:.{decimals}f}{suffix}"


def _safe_read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, f"File not found: {path.name}"
    if path.stat().st_size == 0:
        return None, f"File is empty: {path.name}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None, f"Unexpected JSON root type in {path.name}"
        return data, None
    except Exception as exc:
        return None, f"Failed to parse {path.name}: {exc}"


def _safe_read_jsonl(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not path.exists():
        return [], f"File not found: {path.name}"
    if path.stat().st_size == 0:
        return [], None
    records: list[dict[str, Any]] = []
    malformed = 0
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    item = json.loads(stripped)
                    if isinstance(item, dict):
                        records.append(item)
                    else:
                        malformed += 1
                except json.JSONDecodeError:
                    malformed += 1
    except Exception as exc:
        return [], f"Failed to read {path.name}: {exc}"

    warn = f"Skipped {malformed} malformed line(s) in {path.name}" if malformed else None
    return records, warn


def _safe_read_csv(path: Path, parse_timestamp: bool = True) -> tuple[pd.DataFrame, str | None]:
    if not path.exists():
        return pd.DataFrame(), f"File not found: {path.name}"
    if path.stat().st_size == 0:
        return pd.DataFrame(), f"File is empty: {path.name}"
    try:
        df = pd.read_csv(path)
        if parse_timestamp and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df = df.sort_values("timestamp").reset_index(drop=True)
        return df, None
    except Exception as exc:
        return pd.DataFrame(), f"Failed to read {path.name}: {exc}"


# ---------------------------------------------------------------------------
# Operational Phase 4 Loaders (Hopsworks Read-Only + Automatic Local Fallback)
# ---------------------------------------------------------------------------

from forecast_ledger_state import STATE_FEATURE_GROUP, alerts_from_report_prompt, latest_checkpoint

HOPSWORKS_FORECAST_LEDGER_FG = ("forecast_ledger", 1)
HOPSWORKS_AGENT_CALL_LOG_FG = ("agent_call_log", 1)
HOPSWORKS_DRIFT_LOG_FG = ("drift_log", 1)
HOPSWORKS_LIVE_FEATURES_FG = ("weather_features", 2)

REQUIRED_LIVE_OBSERVATION_COLUMNS = (
    "timestamp",
    "us_aqi",
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction",
)
DEFAULT_LIVE_WINDOW_HOURS = 168


def _sanitize_error_message(exc: Exception, secrets: list[str | None] | None = None) -> str:
    """Return a concise error string guaranteed never to echo secret values."""
    msg = f"{type(exc).__name__}: {exc}".strip()
    for secret in secrets or []:
        if secret and len(secret) >= 4:
            msg = msg.replace(secret, "[REDACTED]")
    if len(msg) > 260:
        msg = msg[:257] + "..."
    return msg


def _parse_json_dict(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return dict(val)
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return {}
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _to_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
        num = float(val)
        return num if np.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _to_optional_int(val: Any) -> int | None:
    num = _to_optional_float(val)
    return int(round(num)) if num is not None else None


def _to_optional_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    try:
        if pd.isna(val):
            return None
    except TypeError:
        pass
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no"}:
            return False
        return None
    return bool(val)


def _to_optional_str(val: Any, default: str | None = None) -> str | None:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except TypeError:
        pass
    text = str(val)
    return text if text != "" else default


def _parse_utc_timestamp(ts_val: Any) -> pd.Timestamp:
    """Parse any timestamp to UTC for reliable chronological sorting."""
    if ts_val is None:
        return pd.Timestamp("1970-01-01T00:00:00Z")
    try:
        if pd.isna(ts_val):
            return pd.Timestamp("1970-01-01T00:00:00Z")
        ts = pd.to_datetime(ts_val)
        if ts.tzinfo is None:
            return ts.tz_localize("Asia/Karachi").tz_convert("UTC")
        return ts.tz_convert("UTC")
    except Exception:
        return pd.Timestamp("1970-01-01T00:00:00Z")


def _format_karachi_naive_iso(ts_val: Any) -> str | None:
    """
    Normalize forecast origin/target timestamps to Asia/Karachi naive ISO-8601
    so Hopsworks UTC timestamps align seamlessly with merged_data.csv and local JSONL.
    """
    if ts_val is None:
        return None
    try:
        if pd.isna(ts_val):
            return None
        ts = pd.to_datetime(ts_val)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Karachi").tz_localize(None)
        return ts.isoformat()
    except Exception:
        return str(ts_val)


def _format_utc_iso(ts_val: Any) -> str | None:
    """Normalize operational event timestamps to UTC ISO-8601 strings."""
    if ts_val is None:
        return None
    try:
        if pd.isna(ts_val):
            return None
        ts = pd.to_datetime(ts_val)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts.isoformat()
    except Exception:
        return str(ts_val)


_RUN_ID_TS_RE = re.compile(r"^run_(\d{8}T\d{6}Z)_")

POST_FIX_INGESTION_CUTOFF_UTC = pd.Timestamp("2026-12-09T15:00:00Z")
POST_FIX_REFRESH_WINDOW_HOURS = 72
MIN_POST_FIX_COMMIT_ROWS = 24

METRIC_PROVENANCE_LABELS: dict[str, str] = {
    "AQI": "Open-Meteo CAMS atmospheric analysis estimate (not a ground AQI monitor)",
    "Temperature": "OpenWeather current station observation + Open-Meteo past-hour NWP analysis",
    "Humidity": "OpenWeather current station observation + Open-Meteo past-hour NWP analysis",
    "Precipitation": "OpenWeather current station observation + Open-Meteo past-hour NWP analysis",
    "Rain probability": "Open-Meteo model-derived probability (live reference) · AgentWeather RF v1 (+24h)",
    "UV": "Open-Meteo radiative model UV estimate (no ground UV sensor available)",
    "Wind speed": "OpenWeather current station + Open-Meteo past-hour NWP analysis (m/s)",
    "Wind direction": "OpenWeather current station + Open-Meteo past-hour NWP analysis",
}


def _current_karachi_hour() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")


def freshness_status(live_df, meta, now=None):
    """Dashboard timestamps are Karachi-local unless explicitly offset."""
    def local(value):
        return pd.to_datetime(_format_karachi_naive_iso(value), errors="coerce")

    hour = _current_karachi_hour() if now is None else local(now).floor("h")
    obs = live_df["timestamp"].max() if live_df is not None and "timestamp" in live_df else None
    times = {"Observation": local(obs), "Forecast origin": local(meta.get("feature_timestamp")),
             "Target (+24h)": local(meta.get("target_timestamp"))}
    labels, warnings = [], []
    for name, stamp in times.items():
        if pd.isna(stamp):
            warnings.append(f"{name} unavailable")
            continue
        labels.append(f"{name} {stamp:%Y-%m-%d %H:%M}")
        if name == "Target (+24h)":
            if stamp <= hour:
                warnings.append("Forecast target has passed")
        elif stamp > hour:
            warnings.append(f"{name} is future-dated")
        elif stamp < hour:
            lag = int((hour - stamp).total_seconds() // 3600)
            warnings.append(f"{name} is stale ({lag} h behind the current hour)")
    return " · ".join(labels), ". ".join(warnings)


def parse_run_id_utc(run_id: Any) -> pd.Timestamp | None:
    if not run_id:
        return None
    match = _RUN_ID_TS_RE.match(str(run_id).strip())
    if not match:
        return None
    try:
        return pd.to_datetime(match.group(1), format="%Y%m%dT%H%M%SZ", utc=True)
    except Exception:
        return None


def is_legacy_future_origin_record(
    rec: dict[str, Any], tolerance_hours: float = 2.0
) -> bool:
    """
    Identify pre-fix legacy forecast records whose `feature_timestamp` was ahead
    of the pipeline's execution timestamp encoded in `run_id` (+ tolerance).
    """
    run_utc = parse_run_id_utc(rec.get("run_id"))
    feat_raw = rec.get("feature_timestamp")
    if run_utc is None or not feat_raw:
        return False
    try:
        feat_utc = _parse_utc_timestamp(feat_raw)
        if feat_utc <= pd.Timestamp("1971-01-01T00:00:00Z"):
            return False
        return bool(feat_utc > run_utc + pd.Timedelta(hours=tolerance_hours))
    except Exception:
        return False


def extract_hudi_commit_provenance(
    feature_group: Any,
    post_fix_cutoff_utc: pd.Timestamp = POST_FIX_INGESTION_CUTOFF_UTC,
    refresh_window_hours: int = POST_FIX_REFRESH_WINDOW_HOURS,
    min_commit_rows: int = MIN_POST_FIX_COMMIT_ROWS,
) -> dict[str, Any]:
    """
    Read-only extraction of Hopsworks Hudi commit provenance for `weather_features` v2.
    Matches Phase 4 `extract_hudi_commit_provenance()` semantics exactly:
    - Uses `floor('h')` (never `ceil('h')`) aligned with Phase 1 hourly ceiling.
    - Distinguishes legacy pre-fix commits (`<= post_fix_cutoff_utc`) from verified
      post-fix commits (`> post_fix_cutoff_utc` with >= 24 written rows).
    - Never silently treats unavailable commit metadata as verified.
    """
    provenance: dict[str, Any] = {
        "commit_metadata_verified": False,
        "error": None,
        "post_fix_cutoff_utc": post_fix_cutoff_utc.isoformat(),
        "post_fix_commit_count": 0,
        "legacy_commit_count": 0,
        "partial_post_fix_commit_count": 0,
        "latest_any_commit_karachi": None,
        "latest_post_fix_commit_karachi": None,
        "latest_post_fix_ceiling_karachi": None,
        "post_fix_windows_karachi": [],
    }
    try:
        commit_details = feature_group.commit_details()
    except Exception as exc:
        provenance["error"] = f"{type(exc).__name__}: {exc}"
        return provenance

    if not isinstance(commit_details, dict) or not commit_details:
        provenance["error"] = "Hopsworks commit_details() returned empty or non-dict metadata."
        return provenance

    all_commits_khi: list[pd.Timestamp] = []
    post_fix_commits_khi: list[pd.Timestamp] = []
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    for details in commit_details.values():
        if not isinstance(details, dict):
            continue
        committed_on = str(details.get("committedOn") or "").strip()
        if len(committed_on) < 14 or not committed_on[:14].isdigit():
            continue
        utc_ts = pd.to_datetime(committed_on[:14], format="%Y%m%d%H%M%S", utc=True)
        khi_ts = utc_ts.tz_convert("Asia/Karachi").tz_localize(None)
        all_commits_khi.append(khi_ts)

        if utc_ts <= post_fix_cutoff_utc:
            provenance["legacy_commit_count"] += 1
            continue

        has_row_counts = ("rowsInserted" in details) or ("rowsUpdated" in details)
        rows_written = int(details.get("rowsInserted") or 0) + int(details.get("rowsUpdated") or 0)
        if has_row_counts and rows_written < min_commit_rows:
            provenance["partial_post_fix_commit_count"] += 1
            continue

        post_fix_commits_khi.append(khi_ts)
        c_floor = khi_ts.floor("h")
        windows.append((c_floor - pd.Timedelta(hours=int(refresh_window_hours)), c_floor))

    if not all_commits_khi:
        provenance["error"] = "No valid committedOn timestamps found in Hopsworks commit_details()."
        return provenance

    provenance["commit_metadata_verified"] = True
    provenance["latest_any_commit_karachi"] = max(all_commits_khi).isoformat()
    provenance["post_fix_commit_count"] = len(post_fix_commits_khi)

    if post_fix_commits_khi:
        latest_pf = max(post_fix_commits_khi)
        provenance["latest_post_fix_commit_karachi"] = latest_pf.isoformat()
        provenance["latest_post_fix_ceiling_karachi"] = latest_pf.floor("h").isoformat()
        provenance["post_fix_windows_karachi"] = [
            (w_start.isoformat(), w_end.isoformat()) for w_start, w_end in sorted(windows)
        ]

    return provenance


def _select_latest_run_id_from_ledger(ledger_records: list[dict[str, Any]]) -> str | None:
    """
    Select the newest valid run_id chronologically by (target_timestamp,
    feature_timestamp, run_id). Strictly prefers valid non-future-origin runs
    over legacy pre-fix future-origin runs so legacy runs cannot shadow new
    valid runs. Falls back to the newest legacy run only if no valid run exists.
    """
    valid_by_run: dict[str, tuple[pd.Timestamp, pd.Timestamp, str]] = {}
    legacy_by_run: dict[str, tuple[pd.Timestamp, pd.Timestamp, str]] = {}

    for rec in ledger_records:
        if not isinstance(rec, dict):
            continue
        run_id = _to_optional_str(rec.get("run_id"))
        if not run_id:
            continue
        tgt_ts = _parse_utc_timestamp(rec.get("target_timestamp"))
        feat_ts = _parse_utc_timestamp(rec.get("feature_timestamp"))
        key = (tgt_ts, feat_ts, run_id)
        bucket = legacy_by_run if is_legacy_future_origin_record(rec) else valid_by_run
        prev = bucket.get(run_id)
        if prev is None or key > prev:
            bucket[run_id] = key

    if valid_by_run:
        return max(valid_by_run.keys(), key=lambda rid: valid_by_run[rid])
    if legacy_by_run:
        return max(legacy_by_run.keys(), key=lambda rid: legacy_by_run[rid])
    return None


def summarize_ledger_run_validity(ledger_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize valid vs. legacy future-origin runs across a forecast ledger."""
    valid_runs: set[str] = set()
    legacy_runs: set[str] = set()
    for rec in ledger_records:
        if not isinstance(rec, dict):
            continue
        rid = _to_optional_str(rec.get("run_id"))
        if not rid:
            continue
        if is_legacy_future_origin_record(rec):
            legacy_runs.add(rid)
        else:
            valid_runs.add(rid)
    valid_runs -= legacy_runs
    return {
        "valid_run_count": len(valid_runs),
        "legacy_future_origin_run_count": len(legacy_runs),
        "legacy_run_ids": sorted(legacy_runs),
    }


def normalize_forecast_ledger_df(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Normalize a Hopsworks forecast_ledger v1 DataFrame and sort chronologically."""
    if df is None or df.empty:
        return []
    records: list[dict[str, Any]] = []
    for raw in df.to_dict(orient="records"):
        run_id = _to_optional_str(raw.get("run_id"))
        metric = _to_optional_str(raw.get("metric"))
        if not run_id or not metric:
            continue
        rec: dict[str, Any] = {
            "run_id": run_id,
            "metric": metric,
            "forecast_value": _to_optional_float(raw.get("forecast_value")),
            "unit": _to_optional_str(raw.get("unit"), ""),
            "feature_timestamp": _format_karachi_naive_iso(raw.get("feature_timestamp")),
            "target_timestamp": _format_karachi_naive_iso(raw.get("target_timestamp")),
            "forecast_horizon_hours": _to_optional_int(raw.get("forecast_horizon_hours")),
            "model_name": _to_optional_str(raw.get("model_name"), ""),
            "model_version": _to_optional_str(raw.get("model_version"), ""),
            "model_family": _to_optional_str(raw.get("model_family"), ""),
            "promotion_candidate": bool(_to_optional_bool(raw.get("promotion_candidate"))),
            "selection_status": _to_optional_str(raw.get("selection_status"), ""),
            "metadata": _parse_json_dict(raw.get("metadata")),
        }
        records.append(rec)

    records.sort(
        key=lambda r: (
            _parse_utc_timestamp(r.get("target_timestamp")),
            _parse_utc_timestamp(r.get("feature_timestamp")),
            str(r.get("run_id") or ""),
            str(r.get("metric") or ""),
        )
    )
    return records


def normalize_agent_call_log_df(
    df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Normalize a Hopsworks agent_call_log v1 DataFrame, sort chronologically, and
    derive the failure/fallback list read-only (`status != 'SUCCESS'`).
    """
    if df is None or df.empty:
        return [], []
    records: list[dict[str, Any]] = []
    for raw in df.to_dict(orient="records"):
        rec: dict[str, Any] = {
            "run_id": _to_optional_str(raw.get("run_id")),
            "timestamp": _format_utc_iso(raw.get("timestamp")),
            "agent_name": _to_optional_str(raw.get("agent_name"), ""),
            "prompt": _to_optional_str(raw.get("prompt"), ""),
            "response": _to_optional_str(raw.get("response"), ""),
            "latency_ms": _to_optional_float(raw.get("latency_ms")),
            "status": _to_optional_str(raw.get("status"), ""),
            "error": _to_optional_str(raw.get("error"), ""),
            "model": _to_optional_str(raw.get("model"), ""),
        }
        records.append(rec)

    records.sort(
        key=lambda r: (
            _parse_utc_timestamp(r.get("timestamp")),
            str(r.get("run_id") or ""),
            str(r.get("agent_name") or ""),
        )
    )
    failures = [r for r in records if str(r.get("status") or "").upper() != "SUCCESS"]
    return records, failures


def normalize_drift_log_df(df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Normalize a Hopsworks drift_log v1 DataFrame, parse `details` JSON, preserve
    nullable `score` as None (never 0.0), and sort chronologically.
    """
    if df is None or df.empty:
        return []
    records: list[dict[str, Any]] = []
    for raw in df.to_dict(orient="records"):
        rec: dict[str, Any] = {
            "run_id": _to_optional_str(raw.get("run_id")),
            "timestamp": _format_utc_iso(raw.get("timestamp")),
            "metric": _to_optional_str(raw.get("metric"), ""),
            "drift_type": _to_optional_str(raw.get("drift_type"), ""),
            "method": _to_optional_str(raw.get("method"), ""),
            "score": _to_optional_float(raw.get("score")),
            "threshold": _to_optional_float(raw.get("threshold")),
            "drift_detected": bool(_to_optional_bool(raw.get("drift_detected"))),
            "status": _to_optional_str(raw.get("status"), ""),
            "action_taken": _to_optional_str(raw.get("action_taken"), ""),
            "details": _parse_json_dict(raw.get("details")),
        }
        records.append(rec)

    records.sort(
        key=lambda r: (
            _parse_utc_timestamp(r.get("timestamp")),
            str(r.get("run_id") or ""),
            str(r.get("drift_type") or ""),
            str(r.get("metric") or ""),
        )
    )
    return records


def reconstruct_remote_shared_state(
    ledger_records: list[dict[str, Any]],
    call_records: list[dict[str, Any]],
    drift_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """
    Reconstruct a read-only shared_state view from Hopsworks operational Feature Groups
    and recover recorded alerts from the matching weather report prompt.
    """
    latest_run_id = _select_latest_run_id_from_ledger(ledger_records)
    if not latest_run_id:
        return None

    latest_ledger = [r for r in ledger_records if r.get("run_id") == latest_run_id]
    forecasts = {str(r["metric"]): r for r in latest_ledger if r.get("metric")}
    sample = latest_ledger[-1]

    run_drifts = [d for d in drift_records if d.get("run_id") == latest_run_id]
    run_calls = [c for c in call_records if c.get("run_id") == latest_run_id]

    ts_candidates = [
        _parse_utc_timestamp(x.get("timestamp"))
        for x in (run_drifts + run_calls)
        if x.get("timestamp")
    ]
    run_timestamp = max(ts_candidates).isoformat() if ts_candidates else None

    matching_reports = [
        c
        for c in run_calls
        if c.get("agent_name") == "weather_report_agent" and str(c.get("response") or "").strip()
    ]
    latest_report_call = matching_reports[-1] if matching_reports else None

    alerts = (
        alerts_from_report_prompt(latest_report_call.get("prompt"), latest_run_id)
        if latest_report_call else None
    )

    drift_detected: bool | None = (
        any(bool(d.get("drift_detected")) for d in run_drifts) if run_drifts else None
    )

    run_validity = summarize_ledger_run_validity(ledger_records)
    latest_is_legacy = any(is_legacy_future_origin_record(r) for r in latest_ledger)

    return {
        "run_id": latest_run_id,
        "run_type": None,
        "run_timestamp": run_timestamp,
        "feature_timestamp": sample.get("feature_timestamp"),
        "target_timestamp": sample.get("target_timestamp"),
        "forecasts": forecasts,
        "alerts": alerts,
        "new_alerts_triggered": bool(alerts) if alerts is not None else None,
        "weather_report": str(latest_report_call["response"]).strip() if latest_report_call else "",
        "weather_report_source": (
            str(latest_report_call.get("model") or "hopsworks:agent_call_log_v1")
            if latest_report_call
            else ""
        ),
        "drift_detected": drift_detected,
        "retrain_triggered": None,
        "node_statuses": {},
        "state_source": "hopsworks_feature_store",
        "latest_run_is_legacy_future_origin": latest_is_legacy,
        "valid_run_count": run_validity["valid_run_count"],
        "legacy_future_origin_run_count": run_validity["legacy_future_origin_run_count"],
    }


def normalize_live_observations_with_provenance(
    df: pd.DataFrame,
    window_hours: int | None = DEFAULT_LIVE_WINDOW_HOURS,
    as_of_karachi: pd.Timestamp | None = None,
    commit_provenance: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], str | None]:
    """
    Normalize a live observations DataFrame (from Hopsworks `weather_features` v2
    or local `merged_data.csv`) using the exact same verified provenance boundaries
    as Phase 4 ForecastAgent and DriftAgent:
    - Strictly excludes future rows (`> as_of_karachi.floor('h')`).
    - When `commit_provenance` is provided (remote Hopsworks mode):
      * Never silently admits unverified rows if `commit_metadata_verified` is False.
      * Never presents legacy pre-fix commits (`post_fix_commit_count == 0`) as
        verified current reference observations.
      * Admits ONLY rows `<= min(as_of_floor, latest_post_fix_commit.floor('h'))`
        that fall inside a verified post-fix commit refresh window `[c_floor - 72h, c_floor]`.
    Returns `(normalized_df, provenance_info, error_str)`.
    """
    provenance: dict[str, Any] = {
        "as_of_karachi": None,
        "latest_commit_karachi": None,
        "effective_ceiling_karachi": None,
        "commit_metadata_verified": None,
        "post_fix_commit_count": None,
        "legacy_commit_count": None,
        "has_verified_post_fix_data": None,
        "rejection_reason": None,
        "excluded_future_rows_count": 0,
        "excluded_post_commit_legacy_rows_count": 0,
        "excluded_pre_fix_legacy_rows_count": 0,
        "future_api_max_timestamp": None,
    }
    if df is None or df.empty:
        return pd.DataFrame(), provenance, "Live observations DataFrame is empty."

    missing_cols = [c for c in REQUIRED_LIVE_OBSERVATION_COLUMNS if c not in df.columns]
    if missing_cols:
        return (
            pd.DataFrame(),
            provenance,
            f"Missing required live observation column(s): {', '.join(missing_cols)}",
        )

    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    out["timestamp"] = ts
    out = out.dropna(subset=["timestamp"])
    if out.empty:
        return pd.DataFrame(), provenance, "Live observations contain no valid timestamps."

    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    now_khi = _current_karachi_hour() if as_of_karachi is None else pd.to_datetime(as_of_karachi)
    if now_khi.tzinfo is not None:
        now_khi = now_khi.tz_convert("Asia/Karachi").tz_localize(None)
    now_khi = now_khi.floor("h")
    provenance["as_of_karachi"] = now_khi.isoformat()

    future_mask = out["timestamp"] > now_khi
    provenance["excluded_future_rows_count"] = int(future_mask.sum())
    if future_mask.any():
        provenance["future_api_max_timestamp"] = out.loc[future_mask, "timestamp"].max().isoformat()

    if commit_provenance is not None:
        verified = bool(commit_provenance.get("commit_metadata_verified"))
        pf_count = int(commit_provenance.get("post_fix_commit_count") or 0)
        leg_count = int(commit_provenance.get("legacy_commit_count") or 0)
        provenance["commit_metadata_verified"] = verified
        provenance["post_fix_commit_count"] = pf_count
        provenance["legacy_commit_count"] = leg_count
        provenance["latest_commit_karachi"] = (
            commit_provenance.get("latest_post_fix_commit_karachi")
            or commit_provenance.get("latest_any_commit_karachi")
        )

        if not verified:
            provenance["has_verified_post_fix_data"] = False
            provenance["rejection_reason"] = "commit_metadata_unavailable"
            provenance["excluded_pre_fix_legacy_rows_count"] = int((out["timestamp"] <= now_khi).sum())
            return (
                pd.DataFrame(),
                provenance,
                f"Hopsworks commit metadata unavailable ({commit_provenance.get('error') or 'unknown'}); "
                "refusing to display unverified rows as current reference observations.",
            )

        windows_raw = commit_provenance.get("post_fix_windows_karachi") or []
        latest_pf_str = commit_provenance.get("latest_post_fix_ceiling_karachi")
        if pf_count == 0 or not windows_raw or not latest_pf_str:
            provenance["has_verified_post_fix_data"] = False
            provenance["rejection_reason"] = "no_post_fix_ingestion_commits"
            provenance["excluded_pre_fix_legacy_rows_count"] = int((out["timestamp"] <= now_khi).sum())
            return (
                pd.DataFrame(),
                provenance,
                "Hopsworks weather_features v2 contains only legacy pre-fix forecast-derived commits "
                f"(latest commit {provenance['latest_commit_karachi']}); awaiting first corrected hourly ingestion.",
            )

        commit_floor = pd.to_datetime(latest_pf_str).floor("h")
        effective_ceiling = min(now_khi, commit_floor)
        provenance["effective_ceiling_karachi"] = effective_ceiling.isoformat()
        provenance["has_verified_post_fix_data"] = True

        in_any_window = pd.Series(False, index=out.index)
        for w_start_raw, w_end_raw in windows_raw:
            w_start = pd.to_datetime(w_start_raw)
            w_end = pd.to_datetime(w_end_raw)
            in_any_window = in_any_window | ((out["timestamp"] >= w_start) & (out["timestamp"] <= w_end))

        post_commit_mask = (out["timestamp"] <= now_khi) & (out["timestamp"] > effective_ceiling)
        pre_fix_mask = (out["timestamp"] <= effective_ceiling) & (~in_any_window)
        provenance["excluded_post_commit_legacy_rows_count"] = int(post_commit_mask.sum())
        provenance["excluded_pre_fix_legacy_rows_count"] = int(pre_fix_mask.sum())

        out = out[(out["timestamp"] <= effective_ceiling) & in_any_window].reset_index(drop=True)
    else:
        provenance["effective_ceiling_karachi"] = now_khi.isoformat()
        out = out[out["timestamp"] <= now_khi].reset_index(drop=True)

    if out.empty:
        return (
            pd.DataFrame(),
            provenance,
            f"No verified reference rows available at or before {provenance['effective_ceiling_karachi']}.",
        )

    # Ensure numeric metric columns are numeric (preserving real NaNs without fabricating 0s)
    for col in REQUIRED_LIVE_OBSERVATION_COLUMNS:
        if col != "timestamp":
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if window_hours is not None and window_hours > 0 and not out.empty:
        max_ts = out["timestamp"].iloc[-1]
        cutoff = max_ts - pd.Timedelta(hours=int(window_hours))
        out = out[out["timestamp"] >= cutoff].reset_index(drop=True)

    return out, provenance, None


def normalize_live_observations_df(
    df: pd.DataFrame,
    window_hours: int | None = DEFAULT_LIVE_WINDOW_HOURS,
    as_of_karachi: pd.Timestamp | None = None,
    commit_provenance: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, str | None]:
    """Backward-compatible wrapper returning `(normalized_df, error_str)`."""
    out, _, err = normalize_live_observations_with_provenance(
        df=df,
        window_hours=window_hours,
        as_of_karachi=as_of_karachi,
        commit_provenance=commit_provenance,
    )
    return out, err


def load_hopsworks_operational_bundle(
    api_key: str | None = None,
    project_name: str | None = None,
    feature_store: Any = None,
    storage_dir: Path = PHASE4_STORAGE_DIR,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """
    Read forecast_ledger v1, agent_call_log v1, drift_log v1, and weather_features v2
    from Hopsworks strictly in READ-ONLY mode (`get_feature_group` + `.read()` only),
    reusing a single Feature Store connection. Never performs writes or FG creation.
    """
    fs = feature_store
    if fs is None:
        if not api_key:
            raise ValueError("HOPSWORKS_API_KEY is required for remote Hopsworks retrieval.")
        import hopsworks

        login_kwargs: dict[str, Any] = {
            "api_key_value": api_key,
            "engine": "python",
        }
        if project_name:
            login_kwargs["project"] = project_name
        project = hopsworks.login(**login_kwargs)
        fs = project.get_feature_store()
        if fs is None:
            raise RuntimeError("Hopsworks login did not return a valid Feature Store handle.")

    warnings: dict[str, str] = {}

    def _read_fg_df(
        fg_name: str, fg_version: int, collect_commit: bool = False
    ) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        try:
            fg = fs.get_feature_group(name=fg_name, version=fg_version)
            if fg is None:
                warnings[fg_name] = f"Feature Group '{fg_name}' v{fg_version} was not found."
                return pd.DataFrame(), None
            commit_prov = extract_hudi_commit_provenance(fg) if collect_commit else None
            df = fg.read()
            return (df if isinstance(df, pd.DataFrame) else pd.DataFrame()), commit_prov
        except Exception as exc:
            warnings[fg_name] = _sanitize_error_message(exc, [api_key])
            return pd.DataFrame(), None

    ledger_df, _ = _read_fg_df(*HOPSWORKS_FORECAST_LEDGER_FG)
    calls_df, _ = _read_fg_df(*HOPSWORKS_AGENT_CALL_LOG_FG)
    drift_df, _ = _read_fg_df(*HOPSWORKS_DRIFT_LOG_FG)
    live_raw_df, live_commit_prov = _read_fg_df(*HOPSWORKS_LIVE_FEATURES_FG, collect_commit=True)

    ledger_records = normalize_forecast_ledger_df(ledger_df)
    call_records, failure_records = normalize_agent_call_log_df(calls_df)
    drift_records = normalize_drift_log_df(drift_df)

    if not ledger_records and not call_records and not drift_records:
        detail = "; ".join(f"{k}: {v}" for k, v in warnings.items()) or "All three Feature Groups returned 0 rows."
        raise RuntimeError(f"Hopsworks returned no operational records ({detail})")

    # Normalize remote live observations strictly within verified post-fix commit refresh windows
    live_df, live_provenance, live_norm_err = normalize_live_observations_with_provenance(
        live_raw_df,
        commit_provenance=live_commit_prov,
    )
    if live_norm_err is None and not live_df.empty:
        live_data_source = "hopsworks"
        live_source_label = "Hopsworks weather_features v2 (verified post-fix)"
        live_fallback_active = False
        live_fallback_reason = None
    elif live_provenance.get("rejection_reason") in (
        "no_post_fix_ingestion_commits",
        "commit_metadata_unavailable",
    ):
        # Do NOT silently mask unverified/legacy remote state with local CSV as if it were live
        live_df = pd.DataFrame()
        live_data_source = "hopsworks_legacy_unverified"
        live_source_label = (
            "Hopsworks weather_features v2 (legacy pre-fix only)"
            if live_provenance.get("rejection_reason") == "no_post_fix_ingestion_commits"
            else "Hopsworks weather_features v2 (commit metadata unverified)"
        )
        live_fallback_active = True
        live_fallback_reason = live_norm_err
    else:
        fallback_detail = warnings.get("weather_features") or live_norm_err or "Unavailable"
        local_live_df, local_live_err = load_live_merged_data(root=root)
        live_df, live_provenance, _ = normalize_live_observations_with_provenance(local_live_df)
        live_data_source = "local_fallback"
        live_source_label = "Local merged_data.csv fallback"
        live_fallback_active = True
        live_fallback_reason = (
            f"Hopsworks weather_features v2 unavailable ({fallback_detail}); "
            f"using local merged_data.csv fallback."
            if local_live_err is None
            else f"Hopsworks weather_features v2 unavailable ({fallback_detail}) and local fallback failed ({local_live_err})."
        )

    reconstructed_state = reconstruct_remote_shared_state(
        ledger_records=ledger_records,
        call_records=call_records,
        drift_records=drift_records,
    )
    if reconstructed_state:
        checkpoint_df, _ = _read_fg_df(*STATE_FEATURE_GROUP)
        try:
            checkpoint = latest_checkpoint(checkpoint_df, run_id=reconstructed_state["run_id"])
        except (ValueError, OSError, KeyError) as exc:
            warnings[STATE_FEATURE_GROUP[0]] = _sanitize_error_message(exc, [api_key])
            checkpoint = {}
        if checkpoint:
            dashboard_keys = (
                "run_type", "run_timestamp", "alerts", "new_alerts_triggered",
                "weather_report", "weather_report_source", "drift_detected",
                "retrain_triggered", "node_statuses", "state_source",
            )
            reconstructed_state.update({key: checkpoint[key] for key in dashboard_keys if key in checkpoint})

    return {
        "shared_state": reconstructed_state,
        "forecast_ledger": ledger_records,
        "agent_call_log": call_records,
        "agent_failure_log": failure_records,
        "drift_log": drift_records,
        "live_observations": live_df,
        "live_provenance": live_provenance,
        "live_data_source": live_data_source,
        "live_source_label": live_source_label,
        "live_fallback_active": live_fallback_active,
        "live_fallback_reason": live_fallback_reason,
        "warnings": warnings,
        "data_source": "hopsworks",
        "source_label": "Hopsworks Feature Store (read-only)",
        "fallback_active": False,
        "fallback_reason": None,
    }


def load_phase4_operational_bundle(
    storage_dir: Path = PHASE4_STORAGE_DIR,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Load all Phase 4 local operational state, JSONL logs, and local merged_data.csv safely."""
    shared_state, state_err = _safe_read_json(storage_dir / "shared_state.json")
    ledger_records, ledger_err = _safe_read_jsonl(storage_dir / "forecast_ledger.jsonl")
    call_records, call_err = _safe_read_jsonl(storage_dir / "agent_call_log.jsonl")
    failure_records, failure_err = _safe_read_jsonl(storage_dir / "agent_failure_log.jsonl")
    drift_records, drift_err = _safe_read_jsonl(storage_dir / "drift_log.jsonl")
    raw_live_df, live_err = load_live_merged_data(root=root)
    live_df, live_provenance, norm_err = normalize_live_observations_with_provenance(raw_live_df)
    if live_err is None and norm_err is not None and raw_live_df.empty:
        live_err = norm_err

    return {
        "shared_state": shared_state,
        "forecast_ledger": ledger_records,
        "agent_call_log": call_records,
        "agent_failure_log": failure_records,
        "drift_log": drift_records,
        "live_observations": live_df,
        "live_provenance": live_provenance,
        "live_data_source": "local_csv",
        "live_source_label": "Local merged_data.csv",
        "live_fallback_active": False,
        "live_fallback_reason": live_err,
        "warnings": {
            k: v
            for k, v in {
                "shared_state": state_err,
                "forecast_ledger": ledger_err,
                "agent_call_log": call_err,
                "agent_failure_log": failure_err,
                "drift_log": drift_err,
            }.items()
            if v is not None
        },
        "data_source": "local_jsonl",
        "source_label": "Local JSONL snapshot",
        "fallback_active": False,
        "fallback_reason": None,
    }


def load_operational_bundle_with_fallback(
    api_key: str | None = None,
    project_name: str | None = None,
    storage_dir: Path = PHASE4_STORAGE_DIR,
    feature_store: Any = None,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """
    Attempt read-only retrieval from Hopsworks when credentials (or an injected
    feature_store) are supplied; automatically fall back to local Phase 4 JSONL
    files and merged_data.csv on missing credentials, missing SDK, or remote error.
    """
    clean_key = (api_key or "").strip() or None
    clean_project = (project_name or "").strip() or None

    if clean_key is None and feature_store is None:
        local_bundle = load_phase4_operational_bundle(storage_dir=storage_dir, root=root)
        local_bundle["fallback_reason"] = (
            "HOPSWORKS_API_KEY not configured; reading local phase4_storage/ snapshot."
        )
        return local_bundle

    try:
        return load_hopsworks_operational_bundle(
            api_key=clean_key,
            project_name=clean_project,
            feature_store=feature_store,
            storage_dir=storage_dir,
            root=root,
        )
    except Exception as exc:
        reason = _sanitize_error_message(exc, [clean_key])
        local_bundle = load_phase4_operational_bundle(storage_dir=storage_dir, root=root)
        local_bundle["data_source"] = "local_fallback"
        local_bundle["source_label"] = "Local JSONL fallback"
        local_bundle["fallback_active"] = True
        local_bundle["fallback_reason"] = f"Hopsworks read unavailable ({reason}); using local phase4_storage/ fallback."
        local_bundle["live_data_source"] = "local_fallback"
        local_bundle["live_source_label"] = "Local merged_data.csv fallback"
        local_bundle["live_fallback_active"] = True
        local_bundle["live_fallback_reason"] = f"Hopsworks weather_features v2 unavailable ({reason}); using local merged_data.csv."
        return local_bundle


def prefer_live_snapshot(bundle, snapshot):
    """Use a complete, newer fallback only. Never give it Hudi provenance."""
    from weather_snapshot import utc, validate

    state = snapshot["state"]
    origin = validate(state)
    primary_stamp = (bundle.get("shared_state") or {}).get("feature_timestamp")
    if primary_stamp and origin <= utc(primary_stamp):
        return bundle
    frame = pd.DataFrame(snapshot["observations"])
    live, provenance, error = normalize_live_observations_with_provenance(frame)
    expected = pd.date_range(end=origin.tz_convert("Asia/Karachi").tz_localize(None), periods=24, freq="h")
    if error or not pd.DatetimeIndex(live.timestamp.tail(24)).equals(expected):
        raise ValueError("Incomplete fallback observation window")
    calls = snapshot["calls"]
    primary = bundle.get("data_source") == "hopsworks"
    def prior(key):
        return bundle.get(key, []) if primary else []
    return dict(bundle, shared_state=state, data_source="github_fallback",
                source_label="GitHub Actions · Hopsworks quota fallback",
                live_source_label="Fresh API ingestion · GitHub Actions" if origin == pd.Timestamp.now(tz="UTC").floor("h")
                                  else "API ingestion · GitHub Actions",
                live_data_source="github_fallback", live_provenance=provenance,
                live_observations=live, live_fallback_active=True, fallback_active=True,
                fallback_reason="Hopsworks compute quota frozen at ingestion",
                live_fallback_reason="Using the API observations saved with this forecast",
                forecast_ledger=prior("forecast_ledger") + snapshot["history"],
                drift_log=prior("drift_log") + snapshot["drift"],
                agent_call_log=prior("agent_call_log") + calls,
                agent_failure_log=prior("agent_failure_log") +
                    [r for r in calls if str(r.get("status")).startswith("FAILED")])


def with_github_snapshot(bundle):
    import requests
    try:
        # A new cache key per refresh prevents stale raw-content CDN responses.
        response = requests.get(
            "https://raw.githubusercontent.com/anwarkhushk/AgentWeather/weather-live/live.json",
            params={"window": int(pd.Timestamp.now().timestamp()) // 120}, timeout=10)
        if response.status_code == 404:
            return bundle
        response.raise_for_status()
        return prefer_live_snapshot(bundle, response.json())
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        return dict(bundle, warnings={**bundle.get("warnings", {}),
                                      "fallback": "Could not verify the GitHub forecast snapshot."})


def extract_latest_forecasts(bundle: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Extract the latest forecast dictionary per metric from shared_state (local or
    Hopsworks-reconstructed), falling back read-only to the chronologically newest
    run in forecast_ledger if needed. Never fabricates forecasts.
    """
    state = bundle.get("shared_state")
    data_source = bundle.get("data_source", "local_jsonl")
    ledger = bundle.get("forecast_ledger", [])
    run_validity = summarize_ledger_run_validity(ledger)
    if isinstance(state, dict) and isinstance(state.get("forecasts"), dict) and state["forecasts"]:
        source_desc = (
            "hopsworks:forecast_ledger_v1"
            if data_source == "hopsworks" or state.get("state_source") == "hopsworks_feature_store"
            else "phase4_storage/shared_state.json"
        )
        state_is_legacy = bool(
            state.get("latest_run_is_legacy_future_origin")
            or is_legacy_future_origin_record(
                {
                    "run_id": state.get("run_id"),
                    "feature_timestamp": state.get("feature_timestamp"),
                }
            )
        )
        meta = {
            "source": "github:weather-live" if data_source == "github_fallback" else source_desc,
            "data_source": data_source,
            "run_id": state.get("run_id"),
            "run_type": state.get("run_type"),
            "run_timestamp": state.get("run_timestamp"),
            "feature_timestamp": state.get("feature_timestamp"),
            "target_timestamp": state.get("target_timestamp"),
            "node_statuses": state.get("node_statuses") or {},
            "alerts": state.get("alerts"),
            "new_alerts_triggered": state.get("new_alerts_triggered"),
            "drift_detected": state.get("drift_detected"),
            "retrain_triggered": state.get("retrain_triggered"),
            "latest_run_is_legacy_future_origin": state_is_legacy,
            "valid_run_count": state.get("valid_run_count", run_validity["valid_run_count"]),
            "legacy_future_origin_run_count": state.get(
                "legacy_future_origin_run_count", run_validity["legacy_future_origin_run_count"]
            ),
        }
        return state["forecasts"], meta

    latest_run_id = _select_latest_run_id_from_ledger(ledger)
    if latest_run_id:
        latest_entries = [r for r in ledger if r.get("run_id") == latest_run_id]
        forecasts = {str(r["metric"]): r for r in latest_entries if r.get("metric")}
        first = latest_entries[-1] if latest_entries else {}
        latest_is_legacy = any(is_legacy_future_origin_record(r) for r in latest_entries)
        meta = {
            "source": (
                "hopsworks:forecast_ledger_v1"
                if data_source == "hopsworks"
                else "phase4_storage/forecast_ledger.jsonl (latest run fallback)"
            ),
            "data_source": data_source,
            "run_id": latest_run_id,
            "run_type": None,
            "run_timestamp": None,
            "feature_timestamp": first.get("feature_timestamp"),
            "target_timestamp": first.get("target_timestamp"),
            "node_statuses": {},
            "alerts": None,
            "new_alerts_triggered": None,
            "drift_detected": None,
            "retrain_triggered": None,
            "latest_run_is_legacy_future_origin": latest_is_legacy,
            "valid_run_count": run_validity["valid_run_count"],
            "legacy_future_origin_run_count": run_validity["legacy_future_origin_run_count"],
        }
        return forecasts, meta

    return {}, {
        "source": "unavailable",
        "data_source": data_source,
        "run_id": None,
        "run_type": None,
        "run_timestamp": None,
        "feature_timestamp": None,
        "target_timestamp": None,
        "node_statuses": {},
        "alerts": None,
        "new_alerts_triggered": None,
        "drift_detected": None,
        "retrain_triggered": None,
        "latest_run_is_legacy_future_origin": False,
        "valid_run_count": run_validity["valid_run_count"],
        "legacy_future_origin_run_count": run_validity["legacy_future_origin_run_count"],
    }


def extract_weather_report(bundle: dict[str, Any]) -> dict[str, Any]:
    """
    Resolve the news-style weather report strictly from stored Phase 4 outputs:
    1. Prefer non-empty `shared_state["weather_report"]`.
    2. Otherwise surface the most recent recorded `weather_report_agent` response
       from `agent_call_log`, explicitly noting its provenance.
    Never fabricates report prose.
    """
    state = bundle.get("shared_state") or {}
    is_remote = bundle.get("data_source") == "hopsworks"
    state_report = str(state.get("weather_report") or "").strip()
    if state_report:
        return {
            "available": True,
            "text": state_report,
            "source_label": (
                "Hopsworks Feature Store (agent_call_log v1)"
                if is_remote
                else "GitHub Actions fallback" if bundle.get("data_source") == "github_fallback"
                else "Latest Shared State (phase4_storage/shared_state.json)"
            ),
            "report_source": state.get("weather_report_source") or "shared_state",
            "run_id": state.get("run_id"),
            "timestamp": state.get("run_timestamp"),
            "target_timestamp": state.get("target_timestamp"),
            "status": (state.get("node_statuses") or {}).get("weather_report_agent", "RECORDED"),
            "note": None,
        }

    calls = bundle.get("agent_call_log") or []
    report_calls = [
        c
        for c in calls
        if c.get("agent_name") == "weather_report_agent" and str(c.get("response") or "").strip()
    ]
    if report_calls:
        # Select strictly by newest timestamp (safe for both Hopsworks and local JSONL)
        latest = max(
            report_calls,
            key=lambda c: (_parse_utc_timestamp(c.get("timestamp")), str(c.get("run_id") or "")),
        )
        node_status = (state.get("node_statuses") or {}).get("weather_report_agent")
        log_origin = (
            "Hopsworks `agent_call_log` v1"
            if is_remote
            else "GitHub Actions fallback" if bundle.get("data_source") == "github_fallback"
            else "`agent_call_log.jsonl`"
        )
        note = (
            f"Latest hourly state ({state.get('run_id', 'unknown')}) reported "
            f"`weather_report_agent = {node_status}` (hourly runs without new alerts skip report "
            f"regeneration). Displaying the most recent recorded weather report from {log_origin}."
            if node_status
            else f"Displaying the most recent recorded weather report from {log_origin}."
        )
        return {
            "available": True,
            "text": str(latest["response"]).strip(),
            "source_label": (
                "Hopsworks Feature Store (agent_call_log v1)"
                if is_remote
                else "Latest Recorded Call (phase4_storage/agent_call_log.jsonl)"
            ),
            "report_source": latest.get("model") or "recorded_agent_call",
            "run_id": latest.get("run_id"),
            "timestamp": latest.get("timestamp"),
            "target_timestamp": state.get("target_timestamp"),
            "status": latest.get("status", "RECORDED"),
            "error": latest.get("error"),
            "note": note,
        }

    return {
        "available": False,
        "text": "",
        "source_label": "Unavailable",
        "report_source": None,
        "run_id": state.get("run_id"),
        "timestamp": state.get("run_timestamp"),
        "target_timestamp": state.get("target_timestamp"),
        "status": (state.get("node_statuses") or {}).get("weather_report_agent", "UNAVAILABLE"),
        "note": "No weather report text is recorded in the active operational data source.",
    }


def flatten_drift_records(drift_records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert raw drift_log.jsonl records into a clean tabular DataFrame."""
    if not drift_records:
        return pd.DataFrame()
    rows = []
    for r in drift_records:
        details = r.get("details") if isinstance(r.get("details"), dict) else {}
        rows.append(
            {
                "run_id": r.get("run_id"),
                "timestamp": r.get("timestamp"),
                "drift_type": r.get("drift_type"),
                "metric": r.get("metric"),
                "method": r.get("method"),
                "score": r.get("score"),
                "threshold": r.get("threshold"),
                "drift_detected": bool(r.get("drift_detected", False)),
                "status": r.get("status"),
                "action_taken": r.get("action_taken"),
                "ks_statistic": details.get("ks_statistic"),
                "ks_pvalue": details.get("ks_pvalue"),
                "mean_zscore_shift": details.get("mean_zscore_shift"),
                "zscore_threshold": details.get("zscore_threshold"),
                "live_mean": details.get("live_mean"),
                "reference_mean": details.get("reference_mean"),
                "reference_std": details.get("reference_std"),
                "live_samples": details.get("live_samples"),
                "reference_samples": details.get("reference_samples"),
                "matched_observations": details.get("matched_observations"),
                "min_required_observations": details.get("min_required_observations"),
                "validation_rmse_baseline": details.get("validation_rmse_baseline"),
                "actual_verification_class": details.get("actual_verification_class"),
                "actual_data_provenance": details.get("actual_data_provenance"),
                "excluded_legacy_future_origin_forecasts": details.get(
                    "excluded_legacy_future_origin_forecasts"
                ),
                "note": details.get("note"),
            }
        )
    df = pd.DataFrame(rows)
    if "timestamp" in df.columns:
        df["timestamp_dt"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    return df


# ---------------------------------------------------------------------------
# Live & Historical Observation Loaders
# ---------------------------------------------------------------------------


def load_live_merged_data(root: Path = PROJECT_ROOT) -> tuple[pd.DataFrame, str | None]:
    return _safe_read_csv(root / "merged_data.csv", parse_timestamp=True)


def load_historical_dataset(filename: str, root: Path = PROJECT_ROOT) -> tuple[pd.DataFrame, str | None]:
    return _safe_read_csv(root / filename, parse_timestamp=True)


def load_model_selection_metadata(results_dir: Path = MULTIMETRIC_RESULTS_DIR) -> dict[str, Any]:
    selection, sel_err = _safe_read_json(results_dir / "final_model_selection.json")
    promotion, prom_err = _safe_read_json(results_dir / "promotion_review.json")
    val_df, val_err = _safe_read_csv(results_dir / "final_validation_comparison.csv", parse_timestamp=False)
    test_df, test_err = _safe_read_csv(results_dir / "final_aligned_test_comparison.csv", parse_timestamp=False)
    return {
        "selection": selection or {},
        "promotion": promotion or {},
        "validation_comparison": val_df,
        "test_comparison": test_df,
        "warnings": {
            k: v
            for k, v in {
                "final_model_selection": sel_err,
                "promotion_review": prom_err,
                "validation_comparison": val_err,
                "test_comparison": test_err,
            }.items()
            if v is not None
        },
    }


# ---------------------------------------------------------------------------
# Phase 6 Static Artifact Loaders (EDA & Explainability)
# ---------------------------------------------------------------------------


def load_explainability_bundle(exp_dir: Path = EXPLAINABILITY_DIR) -> dict[str, Any]:
    summary, err = _safe_read_json(exp_dir / "explainability_summary.json")
    aqi_registry_explanation, _ = _safe_read_json(exp_dir / AQI_EXPLANATION_FILENAME)
    tables: dict[str, pd.DataFrame] = {}
    tables_dir = exp_dir / "tables"
    if tables_dir.exists():
        for csv_path in sorted(tables_dir.glob("*.csv")):
            df, _ = _safe_read_csv(csv_path, parse_timestamp=False)
            tables[csv_path.stem] = df

    plots: dict[str, Path] = {}
    plots_dir = exp_dir / "plots"
    if plots_dir.exists():
        for png_path in sorted(plots_dir.glob("*.png")):
            plots[png_path.name] = png_path

    return {
        "summary": summary,
        "aqi_registry_explanation": aqi_registry_explanation,
        "tables": tables,
        "plots": plots,
        "error": err,
    }


def load_eda_bundle(eda_dir: Path = EDA_DIR) -> dict[str, Any]:
    summary, err = _safe_read_json(eda_dir / "eda_summary.json")
    plots: dict[str, Path] = {}
    plots_dir = eda_dir / "plots"
    if plots_dir.exists():
        for png_path in sorted(plots_dir.glob("*.png")):
            plots[png_path.name] = png_path

    return {
        "summary": summary,
        "plots": plots,
        "error": err,
    }


def get_data_availability_status(root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    """Audit presence of expected repository data files (using relative labels only)."""
    expected = [
        ("Shared State", "phase4_storage/shared_state.json", "Operational"),
        ("Forecast Ledger", "phase4_storage/forecast_ledger.jsonl", "Operational"),
        ("Agent Call Log", "phase4_storage/agent_call_log.jsonl", "Operational"),
        ("Agent Failure Log", "phase4_storage/agent_failure_log.jsonl", "Operational"),
        ("Drift Log", "phase4_storage/drift_log.jsonl", "Operational"),
        ("Live Observations", "merged_data.csv", "Live Window"),
        ("Multi-Metric Test Set", "multi_metric_testing_data.csv", "Historical"),
        ("AQI Test Set", "testing_data.csv", "Historical"),
        ("Historical Auxiliary", "historical_auxiliary_data.csv", "Historical"),
        ("Model Selection", "multimetric_results/final_model_selection.json", "Governance"),
        ("Phase 6 EDA Summary", "phase6/eda/eda_summary.json", "Phase 6 EDA"),
        ("Phase 6 Explainability", "phase6/explainability/explainability_summary.json", "Phase 6 XAI"),
    ]
    rows = []
    for label, rel_path, category in expected:
        p = root / rel_path
        exists = p.exists() and p.stat().st_size > 0
        rows.append(
            {
                "label": label,
                "path": rel_path,
                "category": category,
                "available": exists,
                "size_kb": round(p.stat().st_size / 1024.0, 1) if p.exists() else 0.0,
            }
        )
    return rows
