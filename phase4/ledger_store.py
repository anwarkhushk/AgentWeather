import json
from pathlib import Path
import re
from typing import Any
import pandas as pd

from forecast_ledger_state import STATE_FEATURE_GROUP, alerts_from_report_prompt, encode_checkpoint, latest_checkpoint
from materialization import insert_and_materialize
from phase4.config import (
    AGENT_CALL_LOG_FG_NAME,
    AGENT_CALL_LOG_FG_VERSION,
    DRIFT_LOG_FG_NAME,
    DRIFT_LOG_FG_VERSION,
    ENABLE_REMOTE_FEATURE_STORE_WRITES,
    FORECAST_LEDGER_FG_NAME,
    FORECAST_LEDGER_FG_VERSION,
    PHASE4_STORAGE_DIR,
)
from phase4.state import AgentCallLogEntry, DriftLogEntry, ForecastEntry


class LedgerStore:
    """
    Manages persistent storage for:
    1. Forecast Ledger (every 24h-ahead forecast + shared state between runs)
    2. Agent Call Log (every LLM call: prompt, response, latency, status; failed calls form failure log)
    3. Drift Log (every data drift and model drift evaluation event)

    Remote Hopsworks Feature Store writes are strictly opt-in (`enable_remote_writes=False`
    by default) so no remote Feature Groups are created or modified without user approval.
    """

    def __init__(
        self,
        storage_dir: Path | str = PHASE4_STORAGE_DIR,
        enable_remote_writes: bool | None = None,
        feature_store: Any = None,
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.enable_remote_writes = (
            ENABLE_REMOTE_FEATURE_STORE_WRITES
            if enable_remote_writes is None
            else bool(enable_remote_writes)
        )
        self.feature_store = feature_store

        self.forecast_ledger_path = self.storage_dir / "forecast_ledger.jsonl"
        self.agent_call_log_path = self.storage_dir / "agent_call_log.jsonl"
        self.failure_log_path = self.storage_dir / "agent_failure_log.jsonl"
        self.drift_log_path = self.storage_dir / "drift_log.jsonl"
        self.shared_state_path = self.storage_dir / "shared_state.json"

    @staticmethod
    def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        with open(path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, default=str) + "\n")

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    @staticmethod
    def _normalize_ledger_record(rec: dict[str, Any]) -> ForecastEntry:
        normalized = dict(rec)
        meta = normalized.get("metadata", {})
        if isinstance(meta, str):
            try:
                meta = json.loads(meta) if meta.strip() else {}
            except Exception:
                meta = {}
        normalized["metadata"] = meta if isinstance(meta, dict) else {}

        if "model_version" in normalized and normalized["model_version"] is not None:
            normalized["model_version"] = str(normalized["model_version"])
        if "forecast_value" in normalized and normalized["forecast_value"] is not None:
            normalized["forecast_value"] = float(normalized["forecast_value"])
        if (
            "forecast_horizon_hours" in normalized
            and normalized["forecast_horizon_hours"] is not None
        ):
            normalized["forecast_horizon_hours"] = int(
                normalized["forecast_horizon_hours"]
            )
        if "promotion_candidate" in normalized:
            normalized["promotion_candidate"] = bool(normalized["promotion_candidate"])

        for ts_col in ("feature_timestamp", "target_timestamp"):
            val = normalized.get(ts_col)
            if isinstance(val, pd.Timestamp):
                normalized[ts_col] = val.isoformat()
            elif val is not None and not isinstance(val, str):
                normalized[ts_col] = str(val)

        return normalized  # type: ignore[return-value]

    @staticmethod
    def _is_legacy_future_origin_record(
        rec: dict[str, Any], tolerance_hours: float = 2.0
    ) -> bool:
        run_id = str(rec.get("run_id") or "").strip()
        match = re.match(r"^run_(\d{8}T\d{6}Z)_", run_id)
        feat_raw = rec.get("feature_timestamp")
        if not match or not feat_raw:
            return False
        try:
            run_utc = pd.to_datetime(match.group(1), format="%Y%m%dT%H%M%SZ", utc=True)
            feat_ts = pd.to_datetime(feat_raw)
            if feat_ts.tzinfo is None:
                feat_utc = feat_ts.tz_localize("Asia/Karachi").tz_convert("UTC")
            else:
                feat_utc = feat_ts.tz_convert("UTC")
            return bool(feat_utc > run_utc + pd.Timedelta(hours=tolerance_hours))
        except Exception:
            return False

    @classmethod
    def reconstruct_shared_state_from_ledger_records(
        cls,
        records: list[dict[str, Any]],
        source: str = "forecast_ledger",
    ) -> dict[str, Any]:
        """
        Reconstruct the previous run's shared forecast state (`run_id`,
        `feature_timestamp`, `target_timestamp`, `forecasts`) from Forecast
        Ledger records without altering the Forecast Ledger schema.
        Strictly prefers valid non-future-origin runs over legacy pre-fix
        future-origin runs so legacy runs cannot shadow newer valid runs.
        """
        valid_records = [
            cls._normalize_ledger_record(r)
            for r in records
            if isinstance(r, dict) and r.get("run_id") and r.get("metric")
        ]
        if not valid_records:
            return {}

        non_legacy_records = [
            r for r in valid_records if not cls._is_legacy_future_origin_record(r)
        ]
        pool = non_legacy_records if non_legacy_records else valid_records

        run_order: dict[str, tuple[pd.Timestamp, str, int]] = {}
        for idx, rec in enumerate(pool):
            r_id = str(rec["run_id"])
            raw_ts = rec.get("target_timestamp") or rec.get("feature_timestamp") or "1970-01-01T00:00:00Z"
            try:
                parsed_ts = pd.to_datetime(raw_ts)
                if parsed_ts.tzinfo is None:
                    parsed_ts = parsed_ts.tz_localize("Asia/Karachi").tz_convert("UTC")
                else:
                    parsed_ts = parsed_ts.tz_convert("UTC")
            except Exception:
                parsed_ts = pd.Timestamp("1970-01-01T00:00:00Z")

            prev_key = run_order.get(r_id)
            candidate_key = (parsed_ts, r_id, idx)
            if prev_key is None or candidate_key > prev_key:
                run_order[r_id] = candidate_key

        latest_run_id = max(run_order.keys(), key=lambda k: run_order[k])
        latest_records = [
            r for r in pool if str(r.get("run_id")) == latest_run_id
        ]
        forecasts_by_metric = {
            str(r["metric"]): r for r in latest_records if r.get("metric")
        }
        sample = latest_records[-1]
        return {
            "run_id": latest_run_id,
            "feature_timestamp": sample.get("feature_timestamp", ""),
            "target_timestamp": sample.get("target_timestamp", ""),
            "forecasts": forecasts_by_metric,
            "state_source": source,
        }

    def _read_remote_forecast_ledger(self, *, required: bool = False) -> list[ForecastEntry]:
        """
        Read existing records from the remote Hopsworks `forecast_ledger` v1
        Feature Group in strictly read-only mode.
        """
        try:
            fs = self.feature_store
            if fs is None:
                import hopsworks

                project = hopsworks.login(engine="python")
                fs = project.get_feature_store()
                self.feature_store = fs

            fg = fs.get_feature_group(
                name=FORECAST_LEDGER_FG_NAME,
                version=FORECAST_LEDGER_FG_VERSION,
            )
            if fg is None:
                if required:
                    raise RuntimeError("Hopsworks forecast_ledger v1 is missing.")
                return []
            df = fg.read()
            if df is None or len(df) == 0:
                return []
            raw_records = df.to_dict(orient="records")
            return [self._normalize_ledger_record(r) for r in raw_records]
        except Exception:
            if required:
                raise
            return []

    def load_previous_shared_state(
        self,
        use_remote_hopsworks: bool = False,
    ) -> dict[str, Any]:
        """
        Load the most recent shared state saved in the Forecast Ledger between runs.
        Priority:
        1. Local `shared_state.json` if present and non-empty.
        2. Local `forecast_ledger.jsonl` reconstruction if present and non-empty.
        3. Remote Hopsworks `forecast_ledger` v1 reconstruction when local files
           are unavailable and remote access is enabled or a feature_store is attached.
        """
        if self.shared_state_path.exists():
            try:
                with open(self.shared_state_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and data.get("run_id"):
                    return data
            except Exception:
                pass

        local_ledger = self._read_jsonl(self.forecast_ledger_path)
        if local_ledger:
            reconstructed = self.reconstruct_shared_state_from_ledger_records(
                local_ledger,
                source="local_forecast_ledger_jsonl",
            )
            if reconstructed:
                return reconstructed

        if use_remote_hopsworks or self.feature_store is not None:
            remote_records = self._read_remote_forecast_ledger()
            if remote_records:
                return self.reconstruct_shared_state_from_ledger_records(
                    remote_records,
                    source=f"hopsworks:{FORECAST_LEDGER_FG_NAME}_v{FORECAST_LEDGER_FG_VERSION}",
                )

        return {}

    def read_remote_shared_state(self) -> dict[str, Any]:
        # FeatureStore.get_feature_group returns None for an uncreated group.
        if self.feature_store is None:
            import hopsworks

            self.feature_store = hopsworks.login(engine="python").get_feature_store()
        name, version = STATE_FEATURE_GROUP
        fg = self.feature_store.get_feature_group(name=name, version=version)
        return latest_checkpoint(fg.read(), include_inputs=True) if fg is not None else {}

    def recover_legacy_alerts(self, run_id: str) -> list[dict[str, Any]]:
        fg = self.feature_store.get_feature_group(
            name=AGENT_CALL_LOG_FG_NAME, version=AGENT_CALL_LOG_FG_VERSION
        )
        if fg is None:
            return []
        calls = fg.read()
        if calls.empty:
            return []
        matches = calls.loc[
            calls["run_id"].eq(run_id) & calls["agent_name"].eq("weather_report_agent")
        ].sort_values("timestamp")
        if matches.empty:
            return []
        return alerts_from_report_prompt(matches.iloc[-1]["prompt"], run_id) or []

    def save_shared_state(self, state: dict[str, Any]) -> None:
        """Persist a full run checkpoint linked to its forecasts by run_id."""
        serializable = dict(state)
        features = serializable.get("live_features_df")
        if isinstance(features, pd.DataFrame):
            serializable["live_features_df"] = json.loads(
                features.to_json(orient="split", date_format="iso", double_precision=15)
            )
        temp_path = self.shared_state_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(serializable, default=str), encoding="utf-8")
        temp_path.replace(self.shared_state_path)
        if not self.enable_remote_writes:
            return

        name, version = STATE_FEATURE_GROUP
        completed = not state.get("errors") and not any(
            str(status).startswith("FAILED") for status in state.get("node_statuses", {}).values()
        )
        status = self._maybe_write_remote_feature_group(
            fg_name=name,
            fg_version=version,
            description="AgentWeather Forecast Ledger shared LangGraph state by forecast run",
            primary_key=["run_id"],
            event_time="run_timestamp",
            records=[{
                "run_id": state["run_id"],
                "run_timestamp": state["run_timestamp"],
                "completed": completed,
                "checkpoint": encode_checkpoint(serializable),
            }],
        )
        if not status.get("executed"):
            raise RuntimeError(f"Could not persist remote forecast state: {status.get('error', status)}")
        print(f"Saved remote forecast state: {name} v{version} ({state['run_id']})")

    def read_forecast_ledger(
        self,
        use_remote_hopsworks: bool = False,
    ) -> list[ForecastEntry]:
        if use_remote_hopsworks:
            return self._read_remote_forecast_ledger(required=True)
        local_records = self._read_jsonl(self.forecast_ledger_path)
        if local_records:
            return local_records
        if self.feature_store is not None:
            return self._read_remote_forecast_ledger()
        return []

    def read_agent_call_logs(self) -> list[AgentCallLogEntry]:
        return self._read_jsonl(self.agent_call_log_path)

    def read_failure_logs(self) -> list[AgentCallLogEntry]:
        return self._read_jsonl(self.failure_log_path)

    def read_drift_logs(self) -> list[DriftLogEntry]:
        return self._read_jsonl(self.drift_log_path)

    def record_forecasts(self, entries: list[ForecastEntry]) -> dict[str, Any]:
        """Persist forecast ledger records locally and optionally to Hopsworks if approved."""
        self._append_jsonl(self.forecast_ledger_path, entries)
        remote_status = self._maybe_write_remote_feature_group(
            fg_name=FORECAST_LEDGER_FG_NAME,
            fg_version=FORECAST_LEDGER_FG_VERSION,
            description="AgentWeather Forecast Ledger storing every 24h-ahead model forecast",
            primary_key=["run_id", "metric"],
            event_time="target_timestamp",
            records=entries,
        )
        return {"local_saved": len(entries), "remote": remote_status}

    def record_agent_calls(self, entries: list[AgentCallLogEntry]) -> dict[str, Any]:
        """Persist LLM call logs locally (and failed calls to failure log) and optionally to Hopsworks."""
        self._append_jsonl(self.agent_call_log_path, entries)
        failed = [e for e in entries if e.get("status") != "SUCCESS"]
        if failed:
            self._append_jsonl(self.failure_log_path, failed)

        remote_status = self._maybe_write_remote_feature_group(
            fg_name=AGENT_CALL_LOG_FG_NAME,
            fg_version=AGENT_CALL_LOG_FG_VERSION,
            description="AgentWeather Agent LLM Call Log and Failure Log",
            primary_key=["run_id", "agent_name", "timestamp"],
            event_time="timestamp",
            records=entries,
        )
        return {
            "local_saved": len(entries),
            "failures_logged": len(failed),
            "remote": remote_status,
        }

    def record_drift_events(self, entries: list[DriftLogEntry]) -> dict[str, Any]:
        """Persist drift evaluation events locally and optionally to Hopsworks."""
        self._append_jsonl(self.drift_log_path, entries)
        remote_status = self._maybe_write_remote_feature_group(
            fg_name=DRIFT_LOG_FG_NAME,
            fg_version=DRIFT_LOG_FG_VERSION,
            description="AgentWeather Data and Model Drift Log",
            primary_key=["run_id", "metric", "drift_type"],
            event_time="timestamp",
            records=entries,
        )
        return {"local_saved": len(entries), "remote": remote_status}

    @staticmethod
    def _normalize_timestamp_series_to_utc(series: pd.Series) -> pd.Series:
        """
        Interpret timezone-naive timestamps as Asia/Karachi local time and
        convert them to UTC; convert timezone-aware timestamps directly to UTC.
        """
        def _to_utc(val: Any) -> pd.Timestamp:
            ts = pd.to_datetime(val)
            if ts.tzinfo is None:
                return ts.tz_localize("Asia/Karachi").tz_convert("UTC")
            return ts.tz_convert("UTC")

        return series.apply(_to_utc)

    @classmethod
    def _prepare_remote_dataframe(
        cls,
        records: list[dict[str, Any]],
        event_time: str,
    ) -> pd.DataFrame:
        """
        Prepare a DataFrame with explicit Hopsworks/PyArrow-compatible dtypes
        and UTC-normalized timestamps before Feature Store insertion.
        """
        df = pd.DataFrame(records)

        if "model_version" in df.columns:
            df["model_version"] = df["model_version"].astype(str)

        for float_col in ("forecast_value", "latency_ms", "score", "threshold"):
            if float_col in df.columns:
                df[float_col] = pd.to_numeric(
                    df[float_col], errors="coerce"
                ).astype("float64")

        if "forecast_horizon_hours" in df.columns:
            df["forecast_horizon_hours"] = pd.to_numeric(
                df["forecast_horizon_hours"], errors="coerce"
            ).astype("int64")

        for bool_col in ("promotion_candidate", "drift_detected"):
            if bool_col in df.columns:
                df[bool_col] = df[bool_col].astype(bool)

        for ts_col in (event_time, "feature_timestamp"):
            if ts_col in df.columns:
                df[ts_col] = cls._normalize_timestamp_series_to_utc(df[ts_col])

        for col in df.columns:
            if df[col].apply(lambda x: isinstance(x, (dict, list))).any():
                df[col] = df[col].apply(lambda x: json.dumps(x, default=str))

        return df

    def _maybe_write_remote_feature_group(
        self,
        fg_name: str,
        fg_version: int,
        description: str,
        primary_key: list[str],
        event_time: str,
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not records:
            return {"executed": False, "reason": "no_records"}

        if not self.enable_remote_writes:
            return {
                "executed": False,
                "reason": "remote_writes_disabled_pending_user_approval",
                "proposed_feature_group": f"{fg_name}_v{fg_version}",
            }

        try:
            fs = self.feature_store
            if fs is None:
                import hopsworks

                project = hopsworks.login(engine="python")
                fs = project.get_feature_store()
                self.feature_store = fs

            df = self._prepare_remote_dataframe(records=records, event_time=event_time)

            fg = fs.get_or_create_feature_group(
                name=fg_name,
                version=fg_version,
                description=description,
                primary_key=primary_key,
                event_time=event_time,
                online_enabled=False,
                time_travel_format="HUDI",
            )
            insert_and_materialize(fg, df)
            return {
                "executed": True,
                "feature_group": fg_name,
                "version": fg_version,
                "rows_inserted": len(df),
            }
        except Exception as exc:
            return {
                "executed": False,
                "feature_group": fg_name,
                "version": fg_version,
                "error": str(exc),
            }
