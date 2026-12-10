import json
from pathlib import Path
import re
import time
from typing import Any, Callable
import numpy as np
import pandas as pd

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

ACTIVE_JOB_STATES = {
    "INITIALIZING",
    "RUNNING",
    "ACCEPTED",
    "NEW",
    "NEW_SAVING",
    "SUBMITTED",
    "AGGREGATING_LOGS",
    "STARTING_APP_MASTER",
}
TERMINAL_ERROR_STATES = {
    "FAILED",
    "KILLED",
    "FRAMEWORK_FAILURE",
    "APP_MASTER_START_FAILED",
    "INITIALIZATION_FAILED",
}

# Strict wall-clock budgets compatible with the 45-minute GitHub Actions timeout
REMOTE_RUN_BUDGET_SECONDS = 600.0
REMOTE_PER_FG_BUDGET_SECONDS = 300.0
ACTIVE_JOB_WAIT_SECONDS = 180.0
ACTIVE_JOB_POLL_INTERVAL_SECONDS = 10.0
RETRY_BACKOFF_SECONDS = (20.0, 40.0)
MIN_EXECUTION_HEADROOM_SECONDS = 15.0


def _is_job_execution_exception(exc: BaseException) -> bool:
    try:
        from hopsworks.client.exceptions import JobExecutionException

        if isinstance(exc, JobExecutionException):
            return True
    except Exception:
        pass
    return type(exc).__name__ == "JobExecutionException"


def _is_missing_job_exception(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "no materialization job" in msg
        or "no executions found" in msg
        or (type(exc).__name__ == "FeatureStoreException" and "materialization job" in msg)
    )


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
        remote_run_budget_seconds: float = REMOTE_RUN_BUDGET_SECONDS,
        remote_per_fg_budget_seconds: float = REMOTE_PER_FG_BUDGET_SECONDS,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.enable_remote_writes = (
            ENABLE_REMOTE_FEATURE_STORE_WRITES
            if enable_remote_writes is None
            else bool(enable_remote_writes)
        )
        self.feature_store = feature_store
        self.remote_run_budget_seconds = float(remote_run_budget_seconds)
        self.remote_per_fg_budget_seconds = float(remote_per_fg_budget_seconds)
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        # Shared run-level deadline initialized on first remote write; never reset between writes
        self._remote_run_deadline: float | None = None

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

    def _read_remote_forecast_ledger(self) -> list[ForecastEntry]:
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
                return []
            df = fg.read()
            if df is None or len(df) == 0:
                return []
            raw_records = df.to_dict(orient="records")
            return [self._normalize_ledger_record(r) for r in raw_records]
        except Exception:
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

    def save_shared_state(self, state: dict[str, Any]) -> None:
        """Persist shared graph state snapshot to the local Forecast Ledger state file."""
        serializable = {
            "run_id": state.get("run_id"),
            "run_type": state.get("run_type"),
            "run_timestamp": state.get("run_timestamp"),
            "feature_timestamp": state.get("feature_timestamp"),
            "target_timestamp": state.get("target_timestamp"),
            "forecasts": state.get("forecasts", {}),
            "alerts": state.get("alerts", []),
            "new_alerts_triggered": state.get("new_alerts_triggered", False),
            "weather_report": state.get("weather_report", ""),
            "weather_report_source": state.get("weather_report_source", ""),
            "drift_detected": state.get("drift_detected", False),
            "retrain_triggered": state.get("retrain_triggered", False),
            "node_statuses": state.get("node_statuses", {}),
        }
        with open(self.shared_state_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, default=str)

    def read_forecast_ledger(
        self,
        use_remote_hopsworks: bool = False,
    ) -> list[ForecastEntry]:
        local_records = self._read_jsonl(self.forecast_ledger_path)
        if local_records:
            return local_records
        if use_remote_hopsworks or self.feature_store is not None:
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

    @staticmethod
    def _get_materialization_job_safe(feature_group: Any) -> Any | None:
        try:
            return feature_group.materialization_job
        except Exception as exc:
            if _is_missing_job_exception(exc):
                return None
            raise

    @staticmethod
    def _has_active_execution(mat_job: Any) -> tuple[bool, str]:
        if mat_job is None:
            return False, "no_job"
        try:
            execs = mat_job.get_executions() or []
        except Exception:
            execs = []
        for ex in execs[:3]:
            state = str(getattr(ex, "state", "") or "").upper()
            final_status = str(getattr(ex, "final_status", "") or "").upper()
            success = getattr(ex, "success", None)
            if state in ACTIVE_JOB_STATES or (
                final_status == "UNDEFINED"
                and success is None
                and state not in TERMINAL_ERROR_STATES
                and state != "FINISHED"
            ):
                return True, f"id={getattr(ex, 'id', '?')}, state={state}, final_status={final_status}"
        if not execs:
            try:
                final_state = str(mat_job.get_final_state() or "").upper()
                if final_state == "UNDEFINED":
                    return True, "final_state=UNDEFINED"
            except Exception:
                pass
        return False, "idle"

    @classmethod
    def _wait_for_no_active_materialization(
        cls,
        feature_group: Any,
        deadline: float,
        max_wait_seconds: float = ACTIVE_JOB_WAIT_SECONDS,
        poll_interval_seconds: float = ACTIVE_JOB_POLL_INTERVAL_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        mat_job = cls._get_materialization_job_safe(feature_group)
        if mat_job is None:
            return
        wait_deadline = min(deadline, clock_fn() + max_wait_seconds)
        while True:
            active, detail = cls._has_active_execution(mat_job)
            if not active:
                return
            remaining = wait_deadline - clock_fn()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for active materialization job on "
                    f"'{getattr(feature_group, 'name', 'unknown')}' ({detail})."
                )
            sleep_fn(min(poll_interval_seconds, remaining))

    @staticmethod
    def _snapshot_commit_details(feature_group: Any) -> dict[str, dict[str, Any]]:
        try:
            details = feature_group.commit_details()
            return dict(details) if isinstance(details, dict) else {}
        except Exception:
            return {}

    @classmethod
    def _run_materialization_with_deadline(
        cls,
        mat_job: Any,
        deadline: float,
        poll_interval_seconds: float = 5.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        remaining = deadline - clock_fn()
        if remaining <= MIN_EXECUTION_HEADROOM_SECONDS:
            raise TimeoutError(
                f"Insufficient remaining time budget ({remaining:.1f}s) to retry materialization job "
                f"'{getattr(mat_job, 'name', 'unknown')}'."
            )

        config = getattr(mat_job, "config", None) or {}
        default_args = config.get("defaultArgs", "") if isinstance(config, dict) else ""
        execution = mat_job.run(args=default_args, await_termination=False)

        if execution is None:
            while True:
                active, detail = cls._has_active_execution(mat_job)
                if not active:
                    break
                rem = deadline - clock_fn()
                if rem <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for concurrent materialization job "
                        f"'{getattr(mat_job, 'name', 'unknown')}' ({detail})."
                    )
                sleep_fn(min(poll_interval_seconds, rem))
            execs = mat_job.get_executions() or []
            if execs:
                latest = execs[0]
                if getattr(latest, "success", None) is False or str(getattr(latest, "final_status", "")).upper() in TERMINAL_ERROR_STATES:
                    from hopsworks.client.exceptions import JobExecutionException

                    raise JobExecutionException(
                        f"Concurrent materialization execution {getattr(latest, 'id', '?')} failed "
                        f"(state={getattr(latest, 'state', '?')}, final_status={getattr(latest, 'final_status', '?')})."
                    )
            return

        rem_wait = max(1.0, deadline - clock_fn())
        if hasattr(execution, "await_termination"):
            execution.await_termination(timeout=rem_wait)

        exec_id = getattr(execution, "id", None)
        latest_exec = execution
        try:
            execs = mat_job.get_executions() or []
            if exec_id is not None:
                for ex in execs:
                    if getattr(ex, "id", None) == exec_id:
                        latest_exec = ex
                        break
            elif execs:
                latest_exec = execs[0]
        except Exception:
            pass

        success = getattr(latest_exec, "success", None)
        final_status = str(getattr(latest_exec, "final_status", "") or "").upper()
        state = str(getattr(latest_exec, "state", "") or "").upper()

        if success is True or final_status == "SUCCEEDED" or (
            state == "FINISHED" and final_status not in TERMINAL_ERROR_STATES and success is not False
        ):
            return
        if success is False or final_status in TERMINAL_ERROR_STATES or state in TERMINAL_ERROR_STATES:
            from hopsworks.client.exceptions import JobExecutionException

            raise JobExecutionException(
                f"Materialization job '{getattr(mat_job, 'name', 'unknown')}' execution {exec_id} failed "
                f"(state={state}, final_status={final_status})."
            )
        raise TimeoutError(
            f"Materialization job '{getattr(mat_job, 'name', 'unknown')}' execution {exec_id} did not reach "
            f"terminal success within deadline (state={state}, final_status={final_status}, success={success})."
        )

    @staticmethod
    def _normalize_ts_utc_seconds(series: pd.Series) -> pd.Series:
        ts = pd.to_datetime(series, errors="coerce")
        if ts.dt.tz is None:
            return ts.dt.tz_localize("UTC").dt.floor("s")
        return ts.dt.tz_convert("UTC").dt.floor("s")

    @classmethod
    def _build_key_tuples(
        cls,
        df: pd.DataFrame,
        primary_key: list[str],
        ts_columns: set[str],
    ) -> list[tuple[Any, ...]]:
        cols: list[list[Any]] = []
        for col in primary_key:
            if col in ts_columns:
                vals = cls._normalize_ts_utc_seconds(df[col]).tolist()
            else:
                vals = df[col].astype(str).tolist()
            cols.append(vals)
        return list(zip(*cols))

    @classmethod
    def _verify_persisted_records(
        cls,
        feature_group: Any,
        expected_df: pd.DataFrame,
        fg_name: str,
        primary_key: list[str],
        event_time: str,
        before_commits: dict[str, dict[str, Any]],
    ) -> tuple[bool, dict[str, Any]]:
        """
        Verify persisted records in Hopsworks beyond job exit status and aggregate
        row counts. Never applies weather_features minimum-row thresholds to small
        agent log batches; verifies every expected primary key, timestamp, and
        metric/status value (distinguishing legitimate no-ops from failed or
        incomplete publication).
        """
        after_commits = cls._snapshot_commit_details(feature_group)
        new_keys = [k for k in after_commits if k not in before_commits]
        new_rows_written = sum(
            int((after_commits[k] or {}).get("rowsInserted") or 0)
            + int((after_commits[k] or {}).get("rowsUpdated") or 0)
            for k in new_keys
        )

        persisted_df = feature_group.read()
        if persisted_df is None or len(persisted_df) == 0:
            return False, {
                "reason": "feature_group_read_empty",
                "new_commits": len(new_keys),
                "new_rows_written": new_rows_written,
                "expected_records": len(expected_df),
            }

        ts_cols = {c for c in (event_time, "feature_timestamp") if c in expected_df.columns}
        missing_pk_cols = [c for c in primary_key if c not in persisted_df.columns]
        if missing_pk_cols:
            return False, {
                "reason": "persisted_missing_primary_key_columns",
                "missing_columns": missing_pk_cols,
            }

        exp = expected_df.copy()
        exp["_pk_tuple"] = cls._build_key_tuples(exp, primary_key, ts_cols)
        exp = exp.drop_duplicates(subset=["_pk_tuple"], keep="last")

        pers = persisted_df.copy()
        pers["_pk_tuple"] = cls._build_key_tuples(pers, primary_key, ts_cols)
        pers = pers.drop_duplicates(subset=["_pk_tuple"], keep="last")

        expected_key_set = set(exp["_pk_tuple"])
        persisted_key_set = set(pers["_pk_tuple"])
        missing_keys = expected_key_set - persisted_key_set
        if missing_keys:
            reason = (
                "incomplete_forecast_publication"
                if fg_name == FORECAST_LEDGER_FG_NAME
                else "missing_expected_records"
            )
            return False, {
                "reason": reason,
                "expected_records": len(expected_key_set),
                "missing_records": len(missing_keys),
                "missing_sample": [str(k) for k in sorted(missing_keys)[:5]],
                "new_commits": len(new_keys),
                "new_rows_written": new_rows_written,
            }

        exp_idx = exp.set_index("_pk_tuple")
        pers_idx = pers.set_index("_pk_tuple")
        matched_keys = list(exp_idx.index)

        # Verify event_time (and feature_timestamp for forecast_ledger) match on all expected keys
        for ts_col in sorted(ts_cols):
            if ts_col in pers_idx.columns:
                e_ts = cls._normalize_ts_utc_seconds(exp_idx.loc[matched_keys, ts_col]).to_numpy()
                p_ts = cls._normalize_ts_utc_seconds(pers_idx.loc[matched_keys, ts_col]).to_numpy()
                if not np.array_equal(e_ts, p_ts):
                    return False, {
                        "reason": f"persisted_timestamp_mismatch:{ts_col}",
                        "expected_records": len(expected_key_set),
                        "new_commits": len(new_keys),
                        "new_rows_written": new_rows_written,
                    }

        # Verify key payload fields to distinguish legitimate no-op from stale values
        if fg_name == FORECAST_LEDGER_FG_NAME and "forecast_value" in exp_idx.columns and "forecast_value" in pers_idx.columns:
            e_vals = pd.to_numeric(exp_idx.loc[matched_keys, "forecast_value"], errors="coerce").to_numpy(dtype=float)
            p_vals = pd.to_numeric(pers_idx.loc[matched_keys, "forecast_value"], errors="coerce").to_numpy(dtype=float)
            if not np.all(np.isclose(e_vals, p_vals, rtol=1e-4, atol=1e-3, equal_nan=True)):
                return False, {
                    "reason": "forecast_value_mismatch",
                    "expected_records": len(expected_key_set),
                    "new_commits": len(new_keys),
                    "new_rows_written": new_rows_written,
                }
        elif "status" in exp_idx.columns and "status" in pers_idx.columns:
            e_st = exp_idx.loc[matched_keys, "status"].astype(str).to_numpy()
            p_st = pers_idx.loc[matched_keys, "status"].astype(str).to_numpy()
            if not np.array_equal(e_st, p_st):
                return False, {
                    "reason": "persisted_status_mismatch",
                    "expected_records": len(expected_key_set),
                    "new_commits": len(new_keys),
                    "new_rows_written": new_rows_written,
                }

        is_noop = new_rows_written == 0
        return True, {
            "reason": "verified_legitimate_noop" if is_noop else "verified_persisted",
            "is_noop": is_noop,
            "verified_records": len(expected_key_set),
            "new_commits": len(new_keys),
            "new_rows_written": new_rows_written,
        }

    @staticmethod
    def _require_deadline_headroom(
        deadline: float,
        clock_fn: Callable[[], float],
        stage: str,
        fg_name: str,
        fg_version: int,
        required_seconds: float = MIN_EXECUTION_HEADROOM_SECONDS,
    ) -> float:
        remaining = deadline - clock_fn()
        if remaining <= required_seconds:
            raise TimeoutError(
                f"Time budget exhausted before {stage} for {fg_name} v{fg_version} "
                f"(remaining={remaining:.1f}s, required>{required_seconds:.1f}s)."
            )
        return remaining

    @classmethod
    def _resolve_materialization_job(
        cls, insert_result: Any, fg: Any, fg_name: str, fg_version: int
    ) -> Any:
        mat_job = None
        if isinstance(insert_result, tuple) and len(insert_result) > 0 and insert_result[0] is not None:
            mat_job = insert_result[0]
        if mat_job is None:
            mat_job = cls._get_materialization_job_safe(fg)
        if mat_job is None:
            raise RuntimeError(
                f"Materialization job handle unavailable for {fg_name} v{fg_version}; "
                "refusing unbounded wait_for_job=True fallback."
            )
        return mat_job

    @classmethod
    def _write_feature_group_with_recovery(
        cls,
        fg: Any,
        df: pd.DataFrame,
        fg_name: str,
        fg_version: int,
        primary_key: list[str],
        event_time: str,
        deadline: float | None = None,
        budget_seconds: float = REMOTE_PER_FG_BUDGET_SECONDS,
        active_wait_seconds: float = ACTIVE_JOB_WAIT_SECONDS,
        retry_backoffs: tuple[float, ...] = RETRY_BACKOFF_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> dict[str, Any]:
        effective_deadline = (
            min(deadline, clock_fn() + budget_seconds)
            if deadline is not None
            else clock_fn() + budget_seconds
        )
        cls._require_deadline_headroom(
            effective_deadline, clock_fn, "initial upload", fg_name, fg_version
        )
        before_commits = cls._snapshot_commit_details(fg)

        cls._wait_for_no_active_materialization(
            fg,
            deadline=effective_deadline,
            max_wait_seconds=active_wait_seconds,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )

        cls._require_deadline_headroom(
            effective_deadline, clock_fn, "initial insert", fg_name, fg_version
        )
        materialization_retries = 0
        fallback_used = False

        insert_result = fg.insert(
            df, write_options={"start_offline_materialization": False}
        )
        mat_job = cls._resolve_materialization_job(insert_result, fg, fg_name, fg_version)

        try:
            cls._require_deadline_headroom(
                effective_deadline, clock_fn, "initial materialization", fg_name, fg_version
            )
            cls._run_materialization_with_deadline(
                mat_job,
                deadline=effective_deadline,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )
        except Exception as exc:
            if not _is_job_execution_exception(exc):
                raise

            last_exc: BaseException = exc
            recovered = False
            for attempt_idx, backoff_s in enumerate(retry_backoffs, start=1):
                cls._require_deadline_headroom(
                    effective_deadline,
                    clock_fn,
                    f"materialization retry {attempt_idx}/{len(retry_backoffs)}",
                    fg_name,
                    fg_version,
                    required_seconds=backoff_s + MIN_EXECUTION_HEADROOM_SECONDS,
                )

                sleep_fn(backoff_s)
                cls._wait_for_no_active_materialization(
                    fg,
                    deadline=effective_deadline,
                    max_wait_seconds=active_wait_seconds,
                    sleep_fn=sleep_fn,
                    clock_fn=clock_fn,
                )

                cls._require_deadline_headroom(
                    effective_deadline,
                    clock_fn,
                    f"materialization retry execution {attempt_idx}/{len(retry_backoffs)}",
                    fg_name,
                    fg_version,
                )
                materialization_retries = attempt_idx
                try:
                    cls._run_materialization_with_deadline(
                        mat_job,
                        deadline=effective_deadline,
                        sleep_fn=sleep_fn,
                        clock_fn=clock_fn,
                    )
                    recovered = True
                    break
                except Exception as retry_exc:
                    if not _is_job_execution_exception(retry_exc):
                        raise
                    last_exc = retry_exc

            if not recovered:
                raise RuntimeError(
                    f"Materialization failed for {fg_name} v{fg_version} after initial insert and "
                    f"{len(retry_backoffs)} materialization retries: {last_exc}"
                ) from last_exc

        cls._require_deadline_headroom(
            effective_deadline, clock_fn, "persistence verification", fg_name, fg_version, required_seconds=0.0
        )
        verified, verification = cls._verify_persisted_records(
            feature_group=fg,
            expected_df=df,
            fg_name=fg_name,
            primary_key=primary_key,
            event_time=event_time,
            before_commits=before_commits,
        )

        if not verified:
            cls._require_deadline_headroom(
                effective_deadline, clock_fn, "idempotent upsert fallback", fg_name, fg_version
            )
            cls._wait_for_no_active_materialization(
                fg,
                deadline=effective_deadline,
                max_wait_seconds=active_wait_seconds,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )
            cls._require_deadline_headroom(
                effective_deadline, clock_fn, "idempotent fallback insert", fg_name, fg_version
            )
            fallback_used = True
            fb_result = fg.insert(
                df, write_options={"start_offline_materialization": False}
            )
            fb_job = cls._resolve_materialization_job(fb_result, fg, fg_name, fg_version)
            cls._require_deadline_headroom(
                effective_deadline, clock_fn, "idempotent fallback materialization", fg_name, fg_version
            )
            cls._run_materialization_with_deadline(
                fb_job,
                deadline=effective_deadline,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )

            cls._require_deadline_headroom(
                effective_deadline, clock_fn, "post-fallback verification", fg_name, fg_version, required_seconds=0.0
            )
            verified, verification = cls._verify_persisted_records(
                feature_group=fg,
                expected_df=df,
                fg_name=fg_name,
                primary_key=primary_key,
                event_time=event_time,
                before_commits=before_commits,
            )
            if not verified:
                raise RuntimeError(
                    f"Persistence verification failed for {fg_name} v{fg_version} after "
                    f"idempotent upsert fallback: {verification}"
                )

        return {
            "executed": True,
            "feature_group": fg_name,
            "version": fg_version,
            "rows_inserted": len(df),
            "materialization_retries": materialization_retries,
            "fallback_upsert_used": fallback_used,
            "verification": verification,
        }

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
            # Initialize shared run-level remote budget once; never reset between writes
            if self._remote_run_deadline is None:
                self._remote_run_deadline = self._clock_fn() + self.remote_run_budget_seconds

            self._require_deadline_headroom(
                self._remote_run_deadline,
                self._clock_fn,
                "remote write setup",
                fg_name,
                fg_version,
            )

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
            return self._write_feature_group_with_recovery(
                fg=fg,
                df=df,
                fg_name=fg_name,
                fg_version=fg_version,
                primary_key=primary_key,
                event_time=event_time,
                deadline=self._remote_run_deadline,
                budget_seconds=self.remote_per_fg_budget_seconds,
                sleep_fn=self._sleep_fn,
                clock_fn=self._clock_fn,
            )
        except Exception as exc:
            return {
                "executed": False,
                "feature_group": fg_name,
                "version": fg_version,
                "error": str(exc),
            }
