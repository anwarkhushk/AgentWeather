from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from phase4.config import (
    DEFAULT_DRIFT_CONFIG,
    ENABLE_AUTO_RETRAIN_EXECUTION,
    PHASE3_VALIDATION_BASELINES,
    PROJECT_ROOT,
)
from phase4.feature_adapter import transform_live_features_in_memory
from phase4.ledger_store import LedgerStore
from phase4.state import AgentWeatherState, DriftLogEntry, ForecastEntry

METRIC_TO_OBSERVATION_COLUMN = {
    "AQI": "us_aqi",
    "Temperature": "temperature_2m",
    "Humidity": "relative_humidity_2m",
    "Precipitation": "precipitation",
    "UV": "uv_index",
    "Wind speed": "wind_speed_10m",
}


class DriftAgent:
    """
    Phase 4 Drift Agent:
    1. Data Drift:
       Compares live feature distributions against reference training feature
       distributions using the Two-Sample Kolmogorov-Smirnov (KS) statistic
       and standardized mean shift (z-score).
    2. Model Drift:
       Compares recent forecast errors from the Forecast Ledger (for forecasts
       whose 24h target_timestamp has actual observations available) against
       the Phase 3 validation RMSE baseline. Never fabricates future observations;
       reports `insufficient_observations` / `pending_evaluation` when actuals
       are unavailable.
    3. Drift Response:
       Logs every drift check to the Drift Log, alerts the team when drift crosses
       the threshold, and triggers the extra-training workflow safely without
       overwriting or registering models without authorization.
    """

    def __init__(
        self,
        drift_config: dict[str, Any] | None = None,
        validation_baselines: dict[str, float] | None = None,
        ledger_store: LedgerStore | None = None,
        enable_auto_retrain: bool | None = None,
        retrain_callback: Callable[[list[str]], dict[str, Any]] | None = None,
    ):
        self.drift_config = deepcopy(drift_config or DEFAULT_DRIFT_CONFIG)
        self.validation_baselines = deepcopy(
            validation_baselines or PHASE3_VALIDATION_BASELINES
        )
        self.ledger_store = ledger_store or LedgerStore()
        self.enable_auto_retrain = (
            ENABLE_AUTO_RETRAIN_EXECUTION
            if enable_auto_retrain is None
            else bool(enable_auto_retrain)
        )
        self.retrain_callback = retrain_callback

    @staticmethod
    def load_default_reference_df() -> pd.DataFrame:
        ref_path = PROJECT_ROOT / "multi_metric_training_data.csv"
        if not ref_path.exists():
            raise FileNotFoundError(
                f"Reference training dataset not found: {ref_path}"
            )
        return pd.read_csv(ref_path)

    @staticmethod
    def load_default_live_df() -> pd.DataFrame:
        live_path = PROJECT_ROOT / "merged_data.csv"
        if not live_path.exists():
            raise FileNotFoundError(f"Live feature dataset not found: {live_path}")
        return pd.read_csv(live_path)

    def evaluate_data_drift(
        self,
        run_id: str,
        live_df: pd.DataFrame,
        reference_df: pd.DataFrame,
        event_timestamp: str | None = None,
    ) -> dict[str, DriftLogEntry]:
        """
        Compare live features against reference training features using Two-Sample
        Kolmogorov-Smirnov test and standardized mean z-score.
        """
        ts_str = event_timestamp or datetime.now(timezone.utc).isoformat()
        transformed_live = transform_live_features_in_memory(live_df)
        cfg = self.drift_config["data_drift"]
        ks_thresh = float(cfg["ks_statistic_threshold"])
        pval_thresh = float(cfg["ks_pvalue_threshold"])
        z_thresh = float(cfg["zscore_threshold"])
        features = cfg["features_to_monitor"]

        results: dict[str, DriftLogEntry] = {}

        for feat in features:
            if feat not in transformed_live.columns or feat not in reference_df.columns:
                continue

            live_vals = pd.to_numeric(transformed_live[feat], errors="coerce").dropna().to_numpy()
            ref_vals = pd.to_numeric(reference_df[feat], errors="coerce").dropna().to_numpy()

            if len(live_vals) == 0 or len(ref_vals) == 0:
                results[feat] = {
                    "run_id": run_id,
                    "timestamp": ts_str,
                    "metric": feat,
                    "drift_type": "data_drift",
                    "method": cfg["method"],
                    "score": None,
                    "threshold": ks_thresh,
                    "drift_detected": False,
                    "status": "insufficient_observations",
                    "action_taken": "none_insufficient_feature_samples",
                    "details": {},
                }
                continue

            ks_res = ks_2samp(ref_vals, live_vals)
            ks_stat = float(ks_res.statistic)
            ks_pval = float(ks_res.pvalue)

            ref_mean = float(np.mean(ref_vals))
            ref_std = float(np.std(ref_vals))
            live_mean = float(np.mean(live_vals))
            z_shift = (
                abs(live_mean - ref_mean) / ref_std if ref_std > 1e-9 else 0.0
            )

            # Data drift triggers only when KS statistic exceeds threshold with
            # statistical significance AND mean shift exceeds z-score threshold
            drift_detected = bool(
                (ks_stat >= ks_thresh and ks_pval <= pval_thresh)
                and (z_shift >= z_thresh)
            )
            action = (
                "alert_team_and_schedule_extra_training_run"
                if drift_detected
                else "no_action_within_threshold"
            )

            results[feat] = {
                "run_id": run_id,
                "timestamp": ts_str,
                "metric": feat,
                "drift_type": "data_drift",
                "method": cfg["method"],
                "score": round(ks_stat, 4),
                "threshold": ks_thresh,
                "drift_detected": drift_detected,
                "status": "evaluated",
                "action_taken": action,
                "details": {
                    "ks_statistic": round(ks_stat, 4),
                    "ks_pvalue": round(ks_pval, 6),
                    "mean_zscore_shift": round(float(z_shift), 4),
                    "zscore_threshold": z_thresh,
                    "live_mean": round(live_mean, 4),
                    "reference_mean": round(ref_mean, 4),
                    "reference_std": round(ref_std, 4),
                    "live_samples": int(len(live_vals)),
                    "reference_samples": int(len(ref_vals)),
                },
            }

        return results

    @staticmethod
    def _to_karachi_ts_key(val: Any) -> str:
        """
        Normalize a timestamp (naive Asia/Karachi or timezone-aware UTC/Karachi)
        to a consistent Asia/Karachi ISO-seconds string key (`YYYY-MM-DDTHH:MM:SS`).
        """
        ts = pd.to_datetime(val)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Karachi")
        return ts.strftime("%Y-%m-%dT%H:%M:%S")

    def evaluate_model_drift(
        self,
        run_id: str,
        actual_observations_df: pd.DataFrame | None = None,
        forecast_ledger_records: list[ForecastEntry] | None = None,
        event_timestamp: str | None = None,
    ) -> dict[str, DriftLogEntry]:
        """
        Compare recent forecast errors against Phase 3 validation RMSE baselines.
        Supports all 8 metrics:
        - Scalar metrics (`AQI`, `Temperature`, `Humidity`, `Precipitation`, `UV`, `Wind speed`):
          direct squared error against the observed column.
        - `Wind direction`: 2D unit-vector sine/cosine squared error
          `0.5 * ((sin_actual - sin_pred)^2 + (cos_actual - cos_pred)^2)` matching
          the Phase 3 validation RMSE baseline (`0.422827`).
        - `Rain probability`: Brier squared error `(actual_rain - pred_prob)^2` where
          `actual_rain = 1.0 if precipitation > 0.1 else 0.0` (the documented rule
          from `prepare_all_targets.py`), matching the Phase 3 validation baseline (`0.214762`).
        Never fabricates future observations: if matching actual observations for
        forecast `target_timestamp` are not available or fewer than
        `min_matched_observations`, reports `insufficient_observations`.
        """
        ts_str = event_timestamp or datetime.now(timezone.utc).isoformat()
        cfg = self.drift_config["model_drift"]
        ratio_thresh = float(cfg["rmse_ratio_threshold"])
        min_obs = int(cfg["min_matched_observations"])
        lookback = int(cfg["lookback_window_records"])

        ledger = (
            self.ledger_store.read_forecast_ledger()
            if forecast_ledger_records is None
            else list(forecast_ledger_records)
        )

        obs_lookup: pd.DataFrame | None = None
        if actual_observations_df is not None and len(actual_observations_df) > 0:
            obs_df = transform_live_features_in_memory(actual_observations_df)
            obs_df["ts_key"] = obs_df["timestamp"].apply(self._to_karachi_ts_key)
            obs_lookup = obs_df.drop_duplicates(subset=["ts_key"]).set_index("ts_key")

        results: dict[str, DriftLogEntry] = {}

        for metric, val_rmse in self.validation_baselines.items():
            metric_forecasts = [
                r for r in ledger if r.get("metric") == metric
            ][-lookback:]

            matched_errors_sq: list[float] = []
            if obs_lookup is not None:
                for rec in metric_forecasts:
                    target_ts_raw = rec.get("target_timestamp")
                    if not target_ts_raw:
                        continue
                    try:
                        t_key = self._to_karachi_ts_key(target_ts_raw)
                    except Exception:
                        continue
                    if t_key not in obs_lookup.index:
                        continue

                    if metric in METRIC_TO_OBSERVATION_COLUMN:
                        obs_col = METRIC_TO_OBSERVATION_COLUMN[metric]
                        if obs_col in obs_lookup.columns:
                            actual_val = float(obs_lookup.loc[t_key, obs_col])
                            pred_val = float(rec["forecast_value"])
                            matched_errors_sq.append((actual_val - pred_val) ** 2)
                    elif metric == "Wind direction":
                        if (
                            "wind_direction_sin" in obs_lookup.columns
                            and "wind_direction_cos" in obs_lookup.columns
                        ):
                            actual_sin = float(
                                obs_lookup.loc[t_key, "wind_direction_sin"]
                            )
                            actual_cos = float(
                                obs_lookup.loc[t_key, "wind_direction_cos"]
                            )
                            meta = rec.get("metadata") or {}
                            if isinstance(meta, str):
                                try:
                                    meta = json.loads(meta) if meta.strip() else {}
                                except Exception:
                                    meta = {}
                            if (
                                isinstance(meta, dict)
                                and meta.get("predicted_sin") is not None
                                and meta.get("predicted_cos") is not None
                            ):
                                pred_sin = float(meta["predicted_sin"])
                                pred_cos = float(meta["predicted_cos"])
                            else:
                                pred_rad = float(
                                    np.deg2rad(float(rec["forecast_value"]))
                                )
                                pred_sin = float(np.sin(pred_rad))
                                pred_cos = float(np.cos(pred_rad))
                            matched_errors_sq.append(
                                0.5
                                * (
                                    (actual_sin - pred_sin) ** 2
                                    + (actual_cos - pred_cos) ** 2
                                )
                            )
                    elif metric == "Rain probability":
                        if "precipitation" in obs_lookup.columns:
                            actual_precip = float(
                                obs_lookup.loc[t_key, "precipitation"]
                            )
                            actual_rain = 1.0 if actual_precip > 0.1 else 0.0
                            pred_prob = float(rec["forecast_value"])
                            matched_errors_sq.append((actual_rain - pred_prob) ** 2)

            if len(matched_errors_sq) < min_obs:
                results[metric] = {
                    "run_id": run_id,
                    "timestamp": ts_str,
                    "metric": metric,
                    "drift_type": "model_drift",
                    "method": cfg["method"],
                    "score": None,
                    "threshold": ratio_thresh,
                    "drift_detected": False,
                    "status": "insufficient_observations",
                    "action_taken": "pending_evaluation_awaiting_actual_observations",
                    "details": {
                        "matched_observations": len(matched_errors_sq),
                        "min_required_observations": min_obs,
                        "validation_rmse_baseline": round(float(val_rmse), 6),
                        "note": (
                            "24h-ahead target timestamps do not yet have sufficient "
                            "verified actual observations; future actuals are never fabricated."
                        ),
                    },
                }
                continue

            recent_rmse = float(np.sqrt(np.mean(matched_errors_sq)))
            rmse_ratio = recent_rmse / float(val_rmse) if val_rmse > 1e-12 else 0.0
            drift_detected = bool(rmse_ratio > ratio_thresh)
            action = (
                "alert_team_and_schedule_extra_training_run"
                if drift_detected
                else "no_action_within_threshold"
            )

            results[metric] = {
                "run_id": run_id,
                "timestamp": ts_str,
                "metric": metric,
                "drift_type": "model_drift",
                "method": cfg["method"],
                "score": round(rmse_ratio, 4),
                "threshold": ratio_thresh,
                "drift_detected": drift_detected,
                "status": "evaluated",
                "action_taken": action,
                "details": {
                    "recent_rmse": round(recent_rmse, 6),
                    "validation_rmse_baseline": round(float(val_rmse), 6),
                    "rmse_ratio": round(rmse_ratio, 4),
                    "matched_observations": len(matched_errors_sq),
                },
            }

        return results

    def _trigger_safe_retraining_workflow(
        self, drifted_items: list[str]
    ) -> dict[str, Any]:
        """
        Trigger extra-training workflow safely when drift crosses a threshold.
        Does NOT automatically overwrite or re-register models without authorization.
        """
        if self.retrain_callback is not None:
            return self.retrain_callback(drifted_items)

        if not self.enable_auto_retrain:
            return {
                "triggered": True,
                "mode": "safe_scheduled_request_no_auto_overwrite",
                "drifted_metrics": drifted_items,
                "designated_scripts": [
                    "train_multimetric_rf.py",
                    "train_weather_sarimax.py",
                    "train_multimetric_lstm.py",
                    "select_best_models.py",
                    "promotion_review.py",
                ],
                "note": (
                    "Extra training run requested and logged. Automatic model overwrite "
                    "and Hopsworks Model Registry mutation remain disabled pending user approval."
                ),
            }

        return {
            "triggered": True,
            "mode": "authorized_callback_required",
            "drifted_metrics": drifted_items,
        }

    def run_node(
        self,
        state: AgentWeatherState,
        live_df: pd.DataFrame | None = None,
        reference_df: pd.DataFrame | None = None,
        actual_observations_df: pd.DataFrame | None = None,
    ) -> AgentWeatherState:
        """LangGraph node entrypoint for the Drift Agent."""
        run_id = state.get("run_id", "run_default")
        node_statuses = dict(state.get("node_statuses", {}))
        errors = list(state.get("errors", []))
        drift_logs = list(state.get("drift_logs", []))
        notifications = list(state.get("team_notifications", []))

        try:
            state_live_df = state.get("live_features_df")
            if state_live_df is not None and len(state_live_df) > 0:
                live_data = state_live_df
            elif live_df is not None:
                live_data = live_df
            else:
                live_data = self.load_default_live_df()

            ref_data = (
                reference_df
                if reference_df is not None
                else self.load_default_reference_df()
            )

            effective_actual_df = (
                actual_observations_df
                if actual_observations_df is not None
                else live_data
            )

            persisted_ledger = self.ledger_store.read_forecast_ledger()
            state_ledger = list(state.get("forecast_ledger_entries") or [])
            combined_ledger: list[ForecastEntry] = []
            seen_keys: set[tuple[str, str, str]] = set()
            for entry in persisted_ledger + state_ledger:
                if not isinstance(entry, dict):
                    continue
                key = (
                    str(entry.get("run_id", "")),
                    str(entry.get("metric", "")),
                    str(entry.get("target_timestamp", "")),
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    combined_ledger.append(entry)

            data_drift = self.evaluate_data_drift(
                run_id=run_id, live_df=live_data, reference_df=ref_data
            )
            model_drift = self.evaluate_model_drift(
                run_id=run_id,
                actual_observations_df=effective_actual_df,
                forecast_ledger_records=combined_ledger,
            )

            all_entries = list(data_drift.values()) + list(model_drift.values())
            persist_result = self.ledger_store.record_drift_events(all_entries)
            drift_logs.extend(all_entries)

            remote_err = persist_result.get("remote", {}).get("error")
            if remote_err:
                err_msg = f"DriftAgent remote write error: {remote_err}"
                errors.append(err_msg)
                node_status = "FAILED_REMOTE_WRITE"
            else:
                node_status = "SUCCESS"

            drifted_items = [
                f"{e['drift_type']}:{e['metric']} (score={e['score']} > {e['threshold']})"
                for e in all_entries
                if e.get("drift_detected")
            ]
            drift_detected = len(drifted_items) > 0
            retrain_details: dict[str, Any] = {"triggered": False}

            if drift_detected:
                msg = (
                    f"[DRIFT ALERT] Run {run_id}: Drift threshold exceeded for "
                    f"{', '.join(drifted_items)}. Extra training review requested."
                )
                notifications.append(msg)
                retrain_details = self._trigger_safe_retraining_workflow(drifted_items)

            node_statuses["drift_agent"] = node_status
            exec_log = list(state.get("agent_execution_log", []))
            exec_log.append(
                {
                    "agent": "drift_agent",
                    "status": node_status,
                    "drift_detected": drift_detected,
                    "events_evaluated": len(all_entries),
                }
            )
            return {
                **state,
                "drift_events": all_entries,
                "drift_status": node_status,
                "data_drift": data_drift,
                "model_drift": model_drift,
                "drift_detected": drift_detected,
                "retrain_triggered": drift_detected,
                "retrain_action_details": retrain_details,
                "team_notifications": notifications,
                "drift_logs": drift_logs,
                "node_statuses": node_statuses,
                "agent_execution_log": exec_log,
                "errors": errors,
            }
        except Exception as exc:
            err_msg = f"DriftAgent error: {exc}"
            errors.append(err_msg)
            node_statuses["drift_agent"] = "FAILED"
            exec_log = list(state.get("agent_execution_log", []))
            exec_log.append(
                {"agent": "drift_agent", "status": "FAILED", "error": err_msg}
            )
            return {
                **state,
                "drift_events": [],
                "drift_status": "FAILED",
                "data_drift": {},
                "model_drift": {},
                "drift_detected": False,
                "retrain_triggered": False,
                "node_statuses": node_statuses,
                "agent_execution_log": exec_log,
                "errors": errors,
            }
