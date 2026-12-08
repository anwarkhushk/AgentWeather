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
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = Path(__file__).resolve().parent

PHASE4_STORAGE_DIR = PROJECT_ROOT / "phase4_storage"
MULTIMETRIC_RESULTS_DIR = PROJECT_ROOT / "multimetric_results"
EDA_DIR = PROJECT_ROOT / "phase6" / "eda"
EXPLAINABILITY_DIR = PROJECT_ROOT / "phase6" / "explainability"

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
        "live_unit": "m/s (OpenWeatherMap)",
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


def _select_latest_run_id_from_ledger(ledger_records: list[dict[str, Any]]) -> str | None:
    """Select the newest run_id chronologically by (target_timestamp, feature_timestamp, run_id)."""
    best_by_run: dict[str, tuple[pd.Timestamp, pd.Timestamp, str]] = {}
    for rec in ledger_records:
        if not isinstance(rec, dict):
            continue
        run_id = _to_optional_str(rec.get("run_id"))
        if not run_id:
            continue
        tgt_ts = _parse_utc_timestamp(rec.get("target_timestamp"))
        feat_ts = _parse_utc_timestamp(rec.get("feature_timestamp"))
        key = (tgt_ts, feat_ts, run_id)
        prev = best_by_run.get(run_id)
        if prev is None or key > prev:
            best_by_run[run_id] = key
    if not best_by_run:
        return None
    return max(best_by_run.keys(), key=lambda rid: best_by_run[rid])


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
    without fabricating unavailable fields (alerts, node_statuses, run_type, retrain_triggered).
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

    drift_detected: bool | None = (
        any(bool(d.get("drift_detected")) for d in run_drifts) if run_drifts else None
    )

    return {
        "run_id": latest_run_id,
        "run_type": None,
        "run_timestamp": run_timestamp,
        "feature_timestamp": sample.get("feature_timestamp"),
        "target_timestamp": sample.get("target_timestamp"),
        "forecasts": forecasts,
        # Alerts, node_statuses, and retrain_triggered are not stored in Hopsworks FGs;
        # leave as None/{} so the UI never fabricates them.
        "alerts": None,
        "new_alerts_triggered": None,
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
    }


def normalize_live_observations_df(
    df: pd.DataFrame,
    window_hours: int | None = DEFAULT_LIVE_WINDOW_HOURS,
) -> tuple[pd.DataFrame, str | None]:
    """
    Normalize a live observations DataFrame (from Hopsworks `weather_features` v2
    or local `merged_data.csv`):
    - Verify required observation columns exist for all 8 dashboard metrics.
    - Convert UTC/aware timestamps to Asia/Karachi timezone-naive datetime64[ns]
      so timestamps align consistently with forecast_ledger and merged_data.csv.
    - Sort chronologically, drop invalid timestamps, and deduplicate by timestamp.
    - Retain the most recent `window_hours` observation window when requested.
    """
    if df is None or df.empty:
        return pd.DataFrame(), "Live observations DataFrame is empty."

    missing_cols = [c for c in REQUIRED_LIVE_OBSERVATION_COLUMNS if c not in df.columns]
    if missing_cols:
        return pd.DataFrame(), f"Missing required live observation column(s): {', '.join(missing_cols)}"

    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    out["timestamp"] = ts
    out = out.dropna(subset=["timestamp"])
    if out.empty:
        return pd.DataFrame(), "Live observations contain no valid timestamps."

    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    # Ensure numeric metric columns are numeric (preserving real NaNs without fabricating 0s)
    for col in REQUIRED_LIVE_OBSERVATION_COLUMNS:
        if col != "timestamp":
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if window_hours is not None and window_hours > 0 and not out.empty:
        max_ts = out["timestamp"].iloc[-1]
        cutoff = max_ts - pd.Timedelta(hours=int(window_hours))
        out = out[out["timestamp"] >= cutoff].reset_index(drop=True)

    return out, None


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

    def _read_fg_df(fg_name: str, fg_version: int) -> pd.DataFrame:
        try:
            fg = fs.get_feature_group(name=fg_name, version=fg_version)
            if fg is None:
                warnings[fg_name] = f"Feature Group '{fg_name}' v{fg_version} was not found."
                return pd.DataFrame()
            df = fg.read()
            return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        except Exception as exc:
            warnings[fg_name] = _sanitize_error_message(exc, [api_key])
            return pd.DataFrame()

    ledger_df = _read_fg_df(*HOPSWORKS_FORECAST_LEDGER_FG)
    calls_df = _read_fg_df(*HOPSWORKS_AGENT_CALL_LOG_FG)
    drift_df = _read_fg_df(*HOPSWORKS_DRIFT_LOG_FG)
    live_raw_df = _read_fg_df(*HOPSWORKS_LIVE_FEATURES_FG)

    ledger_records = normalize_forecast_ledger_df(ledger_df)
    call_records, failure_records = normalize_agent_call_log_df(calls_df)
    drift_records = normalize_drift_log_df(drift_df)

    if not ledger_records and not call_records and not drift_records:
        detail = "; ".join(f"{k}: {v}" for k, v in warnings.items()) or "All three Feature Groups returned 0 rows."
        raise RuntimeError(f"Hopsworks returned no operational records ({detail})")

    # Normalize remote live observations with automatic fallback to local merged_data.csv
    live_df, live_norm_err = normalize_live_observations_df(live_raw_df)
    if live_norm_err is None and not live_df.empty:
        live_data_source = "hopsworks"
        live_source_label = "Hopsworks weather_features v2 (read-only)"
        live_fallback_active = False
        live_fallback_reason = None
    else:
        fallback_detail = warnings.get("weather_features") or live_norm_err or "Unavailable"
        local_live_df, local_live_err = load_live_merged_data(root=root)
        live_df = local_live_df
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

    return {
        "shared_state": reconstructed_state,
        "forecast_ledger": ledger_records,
        "agent_call_log": call_records,
        "agent_failure_log": failure_records,
        "drift_log": drift_records,
        "live_observations": live_df,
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
    live_df, live_err = load_live_merged_data(root=root)

    return {
        "shared_state": shared_state,
        "forecast_ledger": ledger_records,
        "agent_call_log": call_records,
        "agent_failure_log": failure_records,
        "drift_log": drift_records,
        "live_observations": live_df,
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


def extract_latest_forecasts(bundle: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Extract the latest forecast dictionary per metric from shared_state (local or
    Hopsworks-reconstructed), falling back read-only to the chronologically newest
    run in forecast_ledger if needed. Never fabricates forecasts.
    """
    state = bundle.get("shared_state")
    data_source = bundle.get("data_source", "local_jsonl")
    if isinstance(state, dict) and isinstance(state.get("forecasts"), dict) and state["forecasts"]:
        source_desc = (
            "hopsworks:forecast_ledger_v1"
            if data_source == "hopsworks" or state.get("state_source") == "hopsworks_feature_store"
            else "phase4_storage/shared_state.json"
        )
        meta = {
            "source": source_desc,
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
        }
        return state["forecasts"], meta

    ledger = bundle.get("forecast_ledger", [])
    latest_run_id = _select_latest_run_id_from_ledger(ledger)
    if latest_run_id:
        latest_entries = [r for r in ledger if r.get("run_id") == latest_run_id]
        forecasts = {str(r["metric"]): r for r in latest_entries if r.get("metric")}
        first = latest_entries[-1] if latest_entries else {}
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
