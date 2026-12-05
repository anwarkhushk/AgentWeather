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
# Operational Phase 4 Loaders (Short TTL in Streamlit — never cached forever)
# ---------------------------------------------------------------------------


def load_phase4_operational_bundle(storage_dir: Path = PHASE4_STORAGE_DIR) -> dict[str, Any]:
    """Load all Phase 4 local operational state and JSONL logs safely."""
    shared_state, state_err = _safe_read_json(storage_dir / "shared_state.json")
    ledger_records, ledger_err = _safe_read_jsonl(storage_dir / "forecast_ledger.jsonl")
    call_records, call_err = _safe_read_jsonl(storage_dir / "agent_call_log.jsonl")
    failure_records, failure_err = _safe_read_jsonl(storage_dir / "agent_failure_log.jsonl")
    drift_records, drift_err = _safe_read_jsonl(storage_dir / "drift_log.jsonl")

    return {
        "shared_state": shared_state,
        "forecast_ledger": ledger_records,
        "agent_call_log": call_records,
        "agent_failure_log": failure_records,
        "drift_log": drift_records,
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
    }


def extract_latest_forecasts(bundle: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Extract the latest forecast dictionary per metric from shared_state.json,
    falling back read-only to the newest run in forecast_ledger.jsonl if needed.
    Never fabricates forecasts.
    """
    state = bundle.get("shared_state")
    if isinstance(state, dict) and isinstance(state.get("forecasts"), dict) and state["forecasts"]:
        meta = {
            "source": "phase4_storage/shared_state.json",
            "run_id": state.get("run_id"),
            "run_type": state.get("run_type"),
            "run_timestamp": state.get("run_timestamp"),
            "feature_timestamp": state.get("feature_timestamp"),
            "target_timestamp": state.get("target_timestamp"),
            "node_statuses": state.get("node_statuses", {}),
            "alerts": state.get("alerts", []),
            "new_alerts_triggered": state.get("new_alerts_triggered"),
            "drift_detected": state.get("drift_detected"),
            "retrain_triggered": state.get("retrain_triggered"),
        }
        return state["forecasts"], meta

    ledger = bundle.get("forecast_ledger", [])
    if ledger:
        latest_run_id = ledger[-1].get("run_id")
        latest_entries = [r for r in ledger if r.get("run_id") == latest_run_id]
        forecasts = {str(r["metric"]): r for r in latest_entries if "metric" in r}
        first = latest_entries[0] if latest_entries else {}
        meta = {
            "source": "phase4_storage/forecast_ledger.jsonl (latest run fallback)",
            "run_id": latest_run_id,
            "run_type": None,
            "run_timestamp": None,
            "feature_timestamp": first.get("feature_timestamp"),
            "target_timestamp": first.get("target_timestamp"),
            "node_statuses": {},
            "alerts": [],
            "new_alerts_triggered": None,
            "drift_detected": None,
            "retrain_triggered": None,
        }
        return forecasts, meta

    return {}, {
        "source": "unavailable",
        "run_id": None,
        "run_type": None,
        "run_timestamp": None,
        "feature_timestamp": None,
        "target_timestamp": None,
        "node_statuses": {},
        "alerts": [],
        "new_alerts_triggered": None,
        "drift_detected": None,
        "retrain_triggered": None,
    }


def extract_weather_report(bundle: dict[str, Any]) -> dict[str, Any]:
    """
    Resolve the news-style weather report strictly from stored Phase 4 outputs:
    1. Prefer non-empty `shared_state.json["weather_report"]`.
    2. Otherwise surface the most recent recorded `weather_report_agent` response
       from `agent_call_log.jsonl`, explicitly noting its provenance and why the
       latest hourly shared_state had an empty report.
    Never fabricates report prose.
    """
    state = bundle.get("shared_state") or {}
    state_report = str(state.get("weather_report") or "").strip()
    if state_report:
        return {
            "available": True,
            "text": state_report,
            "source_label": "Latest Shared State (phase4_storage/shared_state.json)",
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
        latest = report_calls[-1]
        node_status = (state.get("node_statuses") or {}).get("weather_report_agent")
        note = (
            f"Latest hourly state ({state.get('run_id', 'unknown')}) reported "
            f"`weather_report_agent = {node_status}` (hourly runs without new alerts skip report "
            "regeneration). Displaying the most recent recorded weather report from `agent_call_log.jsonl`."
            if node_status
            else "Displaying the most recent recorded weather report from `agent_call_log.jsonl`."
        )
        return {
            "available": True,
            "text": str(latest["response"]).strip(),
            "source_label": "Latest Recorded Call (phase4_storage/agent_call_log.jsonl)",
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
        "note": "No weather report text is recorded in shared_state.json or agent_call_log.jsonl.",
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
