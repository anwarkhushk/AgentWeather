
import time
from typing import Any, Callable
import numpy as np
import pandas as pd
import hopsworks
from dotenv import load_dotenv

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

# Strict wall-clock budgets compatible with the 45-minute GitHub Actions workflow timeout
TOTAL_UPLOAD_BUDGET_SECONDS = 900.0
PER_FG_RECOVERY_BUDGET_SECONDS = 360.0
ACTIVE_JOB_WAIT_SECONDS = 180.0
ACTIVE_JOB_POLL_INTERVAL_SECONDS = 10.0
RETRY_BACKOFF_SECONDS = (20.0, 40.0)
MIN_EXECUTION_HEADROOM_SECONDS = 15.0

# Must match phase4/feature_adapter.py & phase6/dashboard/data_loader.py provenance rules
POST_FIX_INGESTION_CUTOFF_UTC = pd.Timestamp("2026-12-09T15:00:00Z")
WEATHER_FEATURES_MIN_POST_FIX_ROWS = 24

# Columns compared to distinguish a legitimate no-op write from stale/failed persistence
FG_VALUE_CHECK_COLUMNS: dict[str, tuple[str, ...]] = {
    "raw_aqi": ("us_aqi", "pm2_5", "pm10"),
    "raw_weather": ("temperature", "humidity", "pressure", "wind_speed", "precipitation"),
    "raw_uv": ("uv_index",),
    "weather_features": ("us_aqi", "temperature", "humidity", "wind_speed", "precipitation", "uv_index"),
}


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
        or type(exc).__name__ == "FeatureStoreException"
        and "materialization job" in msg
    )


def _get_materialization_job_safe(feature_group: Any) -> Any | None:
    try:
        return feature_group.materialization_job
    except Exception as exc:
        if _is_missing_job_exception(exc):
            return None
        raise


def _has_active_execution(mat_job: Any) -> tuple[bool, str]:
    """Check read-only whether the Feature Group's materialization job is currently active."""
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
        if state in ACTIVE_JOB_STATES or (final_status == "UNDEFINED" and success is None and state not in TERMINAL_ERROR_STATES and state != "FINISHED"):
            return True, f"id={getattr(ex, 'id', '?')}, state={state}, final_status={final_status}"
    if not execs:
        try:
            final_state = str(mat_job.get_final_state() or "").upper()
            if final_state == "UNDEFINED":
                return True, "final_state=UNDEFINED"
        except Exception:
            pass
    return False, "idle"


def wait_for_no_active_materialization(
    feature_group: Any,
    deadline: float,
    max_wait_seconds: float = ACTIVE_JOB_WAIT_SECONDS,
    poll_interval_seconds: float = ACTIVE_JOB_POLL_INTERVAL_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> None:
    """
    Bounded wait ensuring no materialization execution is active for this specific
    Feature Group before launching an insert or retry (prevents overlapping writes).
    """
    mat_job = _get_materialization_job_safe(feature_group)
    if mat_job is None:
        return

    wait_deadline = min(deadline, clock_fn() + max_wait_seconds)
    while True:
        active, detail = _has_active_execution(mat_job)
        if not active:
            return
        remaining = wait_deadline - clock_fn()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out waiting for active materialization job on "
                f"'{getattr(feature_group, 'name', 'unknown')}' ({detail})."
            )
        sleep_for = min(poll_interval_seconds, remaining)
        print(
            f"Waiting {sleep_for:.1f}s for active materialization job on "
            f"{getattr(feature_group, 'name', 'unknown')} ({detail})..."
        )
        sleep_fn(sleep_for)


def _snapshot_commit_details(feature_group: Any) -> dict[str, dict[str, Any]]:
    try:
        details = feature_group.commit_details()
        return dict(details) if isinstance(details, dict) else {}
    except Exception:
        return {}


def _run_materialization_with_deadline(
    mat_job: Any,
    deadline: float,
    poll_interval_seconds: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> None:
    """
    Trigger ONLY the offline materialization job (without re-writing to Kafka) and
    wait for termination strictly within the remaining wall-clock deadline.
    """
    remaining = deadline - clock_fn()
    if remaining <= MIN_EXECUTION_HEADROOM_SECONDS:
        raise TimeoutError(
            f"Insufficient remaining time budget ({remaining:.1f}s) to retry materialization job "
            f"'{getattr(mat_job, 'name', 'unknown')}'."
        )

    config = getattr(mat_job, "config", None) or {}
    default_args = config.get("defaultArgs", "") if isinstance(config, dict) else ""
    execution = mat_job.run(args=default_args, await_termination=False)

    # If Job._is_materialization_running() returned None, wait for the running execution
    if execution is None:
        wait_deadline = deadline
        while True:
            active, detail = _has_active_execution(mat_job)
            if not active:
                break
            rem = wait_deadline - clock_fn()
            if rem <= 0:
                raise TimeoutError(
                    f"Timed out waiting for concurrent materialization job '{getattr(mat_job, 'name', 'unknown')}' ({detail})."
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

    # Verify terminal state because Hopsworks ExecutionEngine returns silently on timeout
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

    if success is True or final_status == "SUCCEEDED" or (state == "FINISHED" and final_status not in TERMINAL_ERROR_STATES and success is not False):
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


def _normalize_utc_ts_series(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, errors="coerce")
    if ts.dt.tz is None:
        return ts.dt.tz_localize("UTC").dt.floor("s")
    return ts.dt.tz_convert("UTC").dt.floor("s")


def _has_covering_post_fix_commit(
    commits: dict[str, dict[str, Any]],
    expected_max_ts_utc: pd.Timestamp,
    min_rows: int = WEATHER_FEATURES_MIN_POST_FIX_ROWS,
) -> bool:
    """
    Verify that `weather_features v2` has at least one post-fix Hudi commit
    (`committedOn > POST_FIX_INGESTION_CUTOFF_UTC`, `rowsInserted + rowsUpdated >= 24`)
    whose Asia/Karachi `floor('h')` ceiling covers `expected_max_ts_utc`, preserving
    Phase 4 ForecastAgent and Phase 6 dashboard provenance rules.
    """
    expected_max_khi = expected_max_ts_utc.tz_convert("Asia/Karachi").tz_localize(None).floor("h")
    for details in commits.values():
        if not isinstance(details, dict):
            continue
        committed_on = str(details.get("committedOn") or "").strip()
        if len(committed_on) < 14 or not committed_on[:14].isdigit():
            continue
        utc_ts = pd.to_datetime(committed_on[:14], format="%Y%m%d%H%M%S", utc=True)
        if utc_ts <= POST_FIX_INGESTION_CUTOFF_UTC:
            continue
        rows_written = int(details.get("rowsInserted") or 0) + int(details.get("rowsUpdated") or 0)
        if rows_written < min_rows:
            continue
        commit_floor_khi = utc_ts.tz_convert("Asia/Karachi").tz_localize(None).floor("h")
        if commit_floor_khi >= expected_max_khi:
            return True
    return False


def verify_persisted_feature_group(
    feature_group: Any,
    expected_df: pd.DataFrame,
    fg_name: str,
    before_commits: dict[str, dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """
    Verify persisted data in Hopsworks beyond job exit status and aggregate row counts:
    1. Inspects new Hudi commits since `before_commits`.
    2. Reads back the Feature Group and verifies all expected `(location, timestamp)`
       keys, maximum timestamp freshness, and latest feature values.
    3. Distinguishes a legitimate no-op write (keys, timestamps, values, and provenance
       already persisted identically) from failed persistence (missing keys, stale values,
       or missing post-fix commit provenance for `weather_features v2`).
    """
    after_commits = _snapshot_commit_details(feature_group)
    new_keys = [k for k in after_commits if k not in before_commits]
    new_rows_written = sum(
        int((after_commits[k] or {}).get("rowsInserted") or 0)
        + int((after_commits[k] or {}).get("rowsUpdated") or 0)
        for k in new_keys
    )

    exp = expected_df.copy()
    exp["_ts_utc"] = _normalize_utc_ts_series(exp["timestamp"])
    exp = exp.dropna(subset=["_ts_utc"]).drop_duplicates(subset=["location", "_ts_utc"], keep="last")
    expected_max_ts = exp["_ts_utc"].max()
    expected_keys = set(zip(exp["location"].astype(str), exp["_ts_utc"]))

    persisted_df = feature_group.read()
    if persisted_df is None or len(persisted_df) == 0:
        return False, {
            "reason": "feature_group_read_empty",
            "new_commits": len(new_keys),
            "new_rows_written": new_rows_written,
            "missing_keys": len(expected_keys),
        }

    pers = persisted_df.copy()
    pers["_ts_utc"] = _normalize_utc_ts_series(pers["timestamp"])
    pers = pers.dropna(subset=["_ts_utc"]).drop_duplicates(subset=["location", "_ts_utc"], keep="last")
    persisted_keys = set(zip(pers["location"].astype(str), pers["_ts_utc"]))
    missing_keys = expected_keys - persisted_keys
    persisted_max_ts = pers["_ts_utc"].max()

    if missing_keys:
        return False, {
            "reason": "missing_expected_keys",
            "new_commits": len(new_keys),
            "new_rows_written": new_rows_written,
            "missing_keys": len(missing_keys),
            "expected_max_ts": expected_max_ts.isoformat(),
            "persisted_max_ts": persisted_max_ts.isoformat() if pd.notna(persisted_max_ts) else None,
        }

    if pd.isna(persisted_max_ts) or persisted_max_ts < expected_max_ts:
        return False, {
            "reason": "stale_persisted_timestamp",
            "new_commits": len(new_keys),
            "new_rows_written": new_rows_written,
            "expected_max_ts": expected_max_ts.isoformat(),
            "persisted_max_ts": persisted_max_ts.isoformat() if pd.notna(persisted_max_ts) else None,
        }

    # Verify latest expected row values match persisted storage (catches stale legacy values)
    check_cols = [
        c for c in FG_VALUE_CHECK_COLUMNS.get(fg_name, ())
        if c in exp.columns and c in pers.columns
    ]
    exp_idx = exp.set_index(["location", "_ts_utc"])
    pers_idx = pers.set_index(["location", "_ts_utc"])
    value_mismatches: list[str] = []
    # Check latest 24 expected rows (or all if fewer) so legacy values cannot masquerade as no-op
    tail_keys = list(exp_idx.sort_index().index[-min(24, len(exp_idx)):])
    for col in check_cols:
        e_vals = pd.to_numeric(exp_idx.loc[tail_keys, col], errors="coerce").to_numpy(dtype=float)
        p_vals = pd.to_numeric(pers_idx.loc[tail_keys, col], errors="coerce").to_numpy(dtype=float)
        both_nan = np.isnan(e_vals) & np.isnan(p_vals)
        close = np.isclose(e_vals, p_vals, rtol=1e-4, atol=1e-3, equal_nan=True)
        if not np.all(both_nan | close):
            value_mismatches.append(col)

    if value_mismatches:
        return False, {
            "reason": "persisted_value_mismatch",
            "mismatched_columns": value_mismatches,
            "new_commits": len(new_keys),
            "new_rows_written": new_rows_written,
            "expected_max_ts": expected_max_ts.isoformat(),
        }

    # Preserve dashboard & ForecastAgent post-fix provenance requirement for weather_features v2
    if fg_name == "weather_features":
        min_required = min(WEATHER_FEATURES_MIN_POST_FIX_ROWS, len(exp))
        has_valid_provenance = _has_covering_post_fix_commit(
            after_commits, expected_max_ts, min_rows=min_required
        )
        if not has_valid_provenance:
            return False, {
                "reason": "missing_verified_post_fix_commit_provenance",
                "new_commits": len(new_keys),
                "new_rows_written": new_rows_written,
                "min_required_rows": min_required,
                "expected_max_ts": expected_max_ts.isoformat(),
            }

    is_noop = new_rows_written == 0
    return True, {
        "reason": "verified_legitimate_noop" if is_noop else "verified_persisted",
        "is_noop": is_noop,
        "new_commits": len(new_keys),
        "new_rows_written": new_rows_written,
        "verified_keys": len(expected_keys),
        "expected_max_ts": expected_max_ts.isoformat(),
    }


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


def _resolve_materialization_job(insert_result: Any, feature_group: Any, fg_name: str, fg_version: int) -> Any:
    mat_job = None
    if isinstance(insert_result, tuple) and len(insert_result) > 0 and insert_result[0] is not None:
        mat_job = insert_result[0]
    if mat_job is None:
        mat_job = _get_materialization_job_safe(feature_group)
    if mat_job is None:
        raise RuntimeError(
            f"Materialization job handle unavailable for {fg_name} v{fg_version}; "
            "refusing unbounded wait_for_job=True fallback."
        )
    return mat_job


def upload_feature_group_with_recovery(
    feature_group: Any,
    df: pd.DataFrame,
    fg_name: str,
    fg_version: int,
    deadline: float,
    active_wait_seconds: float = ACTIVE_JOB_WAIT_SECONDS,
    retry_backoffs: tuple[float, ...] = RETRY_BACKOFF_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """
    Safely upload a Phase 1 DataFrame to Hopsworks with deadline-aware materialization recovery:
    1. Verifies remaining deadline headroom and waits (bounded) for any active materialization job.
    2. Produces rows to Kafka via `insert(df, write_options={'start_offline_materialization': False})`
       and runs the returned materialization job with strict deadline-bounded waiting.
    3. On `JobExecutionException`, retries ONLY `materialization_job.run(...)` up to 2 times
       (20s, 40s backoff) without reproducing duplicate Kafka messages.
    4. Verifies persisted keys, timestamps, values, and provenance via `commit_details()` + `read()`.
    5. If materialization succeeded without persisting expected records, allows at most 1
       safe idempotent Hudi upsert fallback (also deadline-bounded), then re-verifies.
    6. Propagates non-retryable errors and timeouts immediately; never silently falls back to
       unbounded `wait_for_job=True`.
    """
    _require_deadline_headroom(deadline, clock_fn, "initial upload", fg_name, fg_version)
    before_commits = _snapshot_commit_details(feature_group)

    wait_for_no_active_materialization(
        feature_group,
        deadline=deadline,
        max_wait_seconds=active_wait_seconds,
        sleep_fn=sleep_fn,
        clock_fn=clock_fn,
    )

    _require_deadline_headroom(deadline, clock_fn, "initial insert", fg_name, fg_version)
    materialization_retries = 0
    fallback_used = False

    print(f"Uploading {len(df)} records to {fg_name} v{fg_version}...")
    insert_result = feature_group.insert(
        df, write_options={"start_offline_materialization": False}
    )
    mat_job = _resolve_materialization_job(insert_result, feature_group, fg_name, fg_version)

    try:
        _require_deadline_headroom(deadline, clock_fn, "initial materialization", fg_name, fg_version)
        _run_materialization_with_deadline(
            mat_job,
            deadline=deadline,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
    except Exception as exc:
        if not _is_job_execution_exception(exc):
            raise

        print(
            f"[{fg_name} v{fg_version}] Initial materialization failed with JobExecutionException ({exc}). "
            f"Retrying materialization job only (max {len(retry_backoffs)} retries)..."
        )
        last_exc: BaseException = exc
        recovered = False
        for attempt_idx, backoff_s in enumerate(retry_backoffs, start=1):
            _require_deadline_headroom(
                deadline,
                clock_fn,
                f"materialization retry {attempt_idx}/{len(retry_backoffs)}",
                fg_name,
                fg_version,
                required_seconds=backoff_s + MIN_EXECUTION_HEADROOM_SECONDS,
            )

            print(
                f"[{fg_name} v{fg_version}] Waiting {backoff_s:.0f}s before materialization retry "
                f"{attempt_idx}/{len(retry_backoffs)}..."
            )
            sleep_fn(backoff_s)

            wait_for_no_active_materialization(
                feature_group,
                deadline=deadline,
                max_wait_seconds=active_wait_seconds,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )

            _require_deadline_headroom(
                deadline,
                clock_fn,
                f"materialization retry execution {attempt_idx}/{len(retry_backoffs)}",
                fg_name,
                fg_version,
            )
            materialization_retries = attempt_idx
            try:
                _run_materialization_with_deadline(
                    mat_job,
                    deadline=deadline,
                    sleep_fn=sleep_fn,
                    clock_fn=clock_fn,
                )
                recovered = True
                print(
                    f"[{fg_name} v{fg_version}] Materialization retry {attempt_idx}/{len(retry_backoffs)} succeeded."
                )
                break
            except Exception as retry_exc:
                if not _is_job_execution_exception(retry_exc):
                    raise
                last_exc = retry_exc
                print(
                    f"[{fg_name} v{fg_version}] Materialization retry {attempt_idx}/{len(retry_backoffs)} "
                    f"failed ({retry_exc})."
                )

        if not recovered:
            raise RuntimeError(
                f"Materialization failed for {fg_name} v{fg_version} after initial insert and "
                f"{len(retry_backoffs)} materialization retries: {last_exc}"
            ) from last_exc

    _require_deadline_headroom(
        deadline, clock_fn, "persistence verification", fg_name, fg_version, required_seconds=0.0
    )
    verified, verification = verify_persisted_feature_group(
        feature_group=feature_group,
        expected_df=df,
        fg_name=fg_name,
        before_commits=before_commits,
    )

    if not verified:
        _require_deadline_headroom(
            deadline, clock_fn, "idempotent upsert fallback", fg_name, fg_version
        )
        print(
            f"[{fg_name} v{fg_version}] Materialization completed but persistence check failed "
            f"({verification}). Attempting single deadline-bounded idempotent upsert fallback..."
        )
        wait_for_no_active_materialization(
            feature_group,
            deadline=deadline,
            max_wait_seconds=active_wait_seconds,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
        _require_deadline_headroom(
            deadline, clock_fn, "idempotent fallback insert", fg_name, fg_version
        )
        fallback_used = True
        fb_result = feature_group.insert(
            df, write_options={"start_offline_materialization": False}
        )
        fb_job = _resolve_materialization_job(fb_result, feature_group, fg_name, fg_version)
        _require_deadline_headroom(
            deadline, clock_fn, "idempotent fallback materialization", fg_name, fg_version
        )
        _run_materialization_with_deadline(
            fb_job,
            deadline=deadline,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )

        _require_deadline_headroom(
            deadline, clock_fn, "post-fallback verification", fg_name, fg_version, required_seconds=0.0
        )
        verified, verification = verify_persisted_feature_group(
            feature_group=feature_group,
            expected_df=df,
            fg_name=fg_name,
            before_commits=before_commits,
        )
        if not verified:
            raise RuntimeError(
                f"Persistence verification failed for {fg_name} v{fg_version} even after "
                f"idempotent upsert fallback: {verification}"
            )

    result = {
        "feature_group": fg_name,
        "version": fg_version,
        "materialization_retries": materialization_retries,
        "fallback_upsert_used": fallback_used,
        "verification": verification,
    }
    print(f"Verified upload for {fg_name} v{fg_version}: {verification}")
    return result


def prepare_raw_weather_payload(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build an isolated copy of weather_df for Hopsworks raw_weather v2 upload.
    raw_weather v2 has a locked bigint schema on precipitation; rounding is
    strictly confined to this isolated copy so weather_data.csv, merged_data.csv,
    and weather_features v2 preserve full float64 precipitation precision.
    """
    payload = weather_df.copy()
    if "precipitation" in payload.columns:
        precip = pd.to_numeric(payload["precipitation"], errors="coerce").fillna(0.0).clip(lower=0.0)
        fractional = int((np.mod(precip.to_numpy(), 1) != 0).sum())
        if fractional > 0:
            print(
                f"Note: Rounding {fractional} fractional precipitation row(s) strictly in "
                "isolated raw_weather v2 payload (bigint schema); weather_features v2 retains float64."
            )
        payload["precipitation"] = np.rint(precip).astype("int64")
    return payload


def main() -> None:
    # 1. Load environment variables
    load_dotenv()

    overall_deadline = time.monotonic() + TOTAL_UPLOAD_BUDGET_SECONDS

    # 2. Connect to Hopsworks
    project = hopsworks.login(engine="python")
    fs = project.get_feature_store()

    print("\nConnected to Hopsworks!")
    print("Feature Store:", fs.name)

    # 3. Load all four datasets
    aqi_df = pd.read_csv("aqi_data.csv")
    weather_df = pd.read_csv("weather_data.csv")
    uv_df = pd.read_csv("uv_data.csv")
    features_df = pd.read_csv("merged_data.csv")

    # 4. Convert Karachi local timestamps to UTC
    for df in [aqi_df, weather_df, uv_df, features_df]:
        df["timestamp"] = (
            pd.to_datetime(df["timestamp"])
            .dt.tz_localize("Asia/Karachi")
            .dt.tz_convert("UTC")
        )

    # 5. Add location identifier
    for df in [aqi_df, weather_df, uv_df, features_df]:
        df["location"] = "karachi"

    # 6. Define upload function with bounded recovery and post-commit verification
    def upload_feature_group(df, name, version, description):
        print(f"\nPreparing Feature Group: {name} v{version}")

        feature_group = fs.get_or_create_feature_group(
            name=name,
            version=version,
            description=description,
            primary_key=["location"],
            event_time="timestamp",
            online_enabled=False,
            time_travel_format="HUDI",
            stream=True
        )

        fg_deadline = min(overall_deadline, time.monotonic() + PER_FG_RECOVERY_BUDGET_SECONDS)
        upload_feature_group_with_recovery(
            feature_group=feature_group,
            df=df,
            fg_name=name,
            fg_version=version,
            deadline=fg_deadline,
        )
        print(f"Successfully uploaded and verified: {name} v{version}")

    # 7. Upload raw AQI
    upload_feature_group(
        aqi_df,
        "raw_aqi",
        2,
        "Raw AQI observations from Open-Meteo Air Quality API"
    )

    # 8. Upload raw weather (isolated bigint cast on precipitation only)
    raw_weather_payload = prepare_raw_weather_payload(weather_df)
    upload_feature_group(
        raw_weather_payload,
        "raw_weather",
        2,
        "Raw weather observations and past-hour analysis"
    )

    # 9. Upload raw UV
    upload_feature_group(
        uv_df,
        "raw_uv",
        1,
        "Raw hourly UV Index forecasts from Open-Meteo API"
    )

    # 10. Upload engineered features (preserves float64 precipitation in weather_features v2)
    upload_feature_group(
        features_df,
        "weather_features",
        2,
        "Merged AQI, weather and UV features with feature engineering"
    )

    print("\nAll datasets uploaded and verified successfully!")


if __name__ == "__main__":
    main()
