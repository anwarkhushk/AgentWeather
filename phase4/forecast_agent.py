import json
import os
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from model_registry_champions import ACTIVE_CHAMPION_CONTRACT, resolve_registry_champion
from phase4.config import (
    AQI_LSTM_FEATURES,
    FINAL_MODEL_SELECTION_PATH,
    FORECAST_HORIZON_HOURS,
    LIVE_FEATURES_FG_NAME,
    LIVE_FEATURES_FG_VERSION,
    LSTM_SEQUENCE_LENGTH,
    MULTIMETRIC_19_FEATURES,
    PROJECT_ROOT,
    PROMOTION_REVIEW_PATH,
    RAIN_CANDIDATE_METADATA_PATH,
    REGISTRY_ARTIFACTS_DIR,
    WEATHER_SARIMAX_FEATURES,
)
from phase4.feature_adapter import (
    MS_TO_KMH,
    POST_FIX_INGESTION_CUTOFF_UTC,
    degrees_to_compass,
    extract_hudi_commit_provenance,
    filter_verified_reference_rows,
    transform_live_features_in_memory,
    validate_model_feature_schemas,
)
from phase4.ledger_store import LedgerStore
from phase4.state import AgentWeatherState, ForecastEntry

STALE_INPUT_THRESHOLD_HOURS = 3.0

METRIC_DATA_PROVENANCE = {
    "AQI": "open_meteo_cams_aqi_analysis_estimate",
    "Temperature": "openweather_current_station_plus_open_meteo_nwp_analysis",
    "Humidity": "openweather_current_station_plus_open_meteo_nwp_analysis",
    "Precipitation": "openweather_current_station_plus_open_meteo_nwp_analysis",
    "Rain probability": "openweather_current_plus_open_meteo_model_probability",
    "UV": "open_meteo_radiative_model_uv_estimate",
    "Wind speed": "openweather_current_station_plus_open_meteo_nwp_analysis",
    "Wind direction": "openweather_current_station_plus_open_meteo_nwp_analysis",
}


def _current_karachi_hour() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")


def _normalize_to_karachi_naive(ts_val: Any) -> pd.Timestamp:
    ts = pd.to_datetime(ts_val)
    if ts.tzinfo is not None:
        return ts.tz_convert("Asia/Karachi").tz_localize(None)
    return ts


class ForecastOriginMismatch(RuntimeError):
    """Abort the graph before any side effects for an unclaimed forecast hour."""


class ForecastAgent:
    """
    Phase 4 Forecast Agent:
    - Fetches the latest live weather & AQI observations (from Hopsworks Feature Store
      `weather_features` v2 when connected, or injected/offline backup DataFrame).
    - Transforms features in memory to match the exact Phase 3 training schemas.
    - Loads the validation-selected models from Hopsworks Model Registry (or the
      verified local registry artifact directory `registry_artifacts/`).
    - Produces 24-hour-ahead point forecasts (for `feature_timestamp + 24h`) for all
      eight required metrics: AQI, Temperature, Precipitation, Rain probability,
      Humidity, UV, Wind speed, and Wind direction.
    - Persists forecast records to the Forecast Ledger.
    """

    def __init__(
        self,
        registry_dir: Path | str = REGISTRY_ARTIFACTS_DIR,
        selection_path: Path | str = FINAL_MODEL_SELECTION_PATH,
        promotion_path: Path | str = PROMOTION_REVIEW_PATH,
        rain_metadata_path: Path | str = RAIN_CANDIDATE_METADATA_PATH,
        ledger_store: LedgerStore | None = None,
        use_remote_hopsworks: bool = False,
        feature_store: Any = None,
        model_registry: Any = None,
    ):
        self.registry_dir = Path(registry_dir)
        self.selection_path = Path(selection_path)
        self.promotion_path = Path(promotion_path)
        self.rain_metadata_path = Path(rain_metadata_path)
        self.ledger_store = ledger_store or LedgerStore()
        self.use_remote_hopsworks = bool(use_remote_hopsworks)
        self.feature_store = feature_store
        self.model_registry = model_registry
        self.post_fix_cutoff_utc = POST_FIX_INGESTION_CUTOFF_UTC
        self._loaded_models: dict[str, Any] = {}
        self._serving_versions = {}
        self._serving_approvals = {}
        self._last_raw_features_df: pd.DataFrame | None = None
        self._last_commit_provenance: dict[str, Any] | None = None

    def _ensure_remote_hopsworks_connected(self) -> None:
        """
        Initialize Hopsworks connection, Feature Store, and Model Registry when
        remote mode (`use_remote_hopsworks=True`) is enabled. Never falls back
        silently if connection or initialization fails.
        """
        if not self.use_remote_hopsworks:
            return

        if self.feature_store is not None and self.model_registry is not None:
            return

        try:
            import hopsworks

            project = hopsworks.login(engine="python")
            if self.feature_store is None:
                self.feature_store = project.get_feature_store()
            if self.model_registry is None:
                self.model_registry = project.get_model_registry()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize remote Hopsworks Feature Store / Model Registry: {exc}"
            ) from exc

        if self.feature_store is None or self.model_registry is None:
            raise RuntimeError(
                "Remote Hopsworks connection did not return a valid Feature Store and Model Registry."
            )

    def load_selection_and_promotion_metadata(self) -> tuple[dict, dict, dict]:
        with open(self.selection_path, "r", encoding="utf-8") as f:
            selection = json.load(f)
        with open(self.promotion_path, "r", encoding="utf-8") as f:
            promotion = json.load(f)
        rain_meta = {}
        if self.rain_metadata_path.exists():
            with open(self.rain_metadata_path, "r", encoding="utf-8") as f:
                rain_meta = json.load(f)
        return selection, promotion, rain_meta

    def fetch_latest_raw_features(
        self, live_df: pd.DataFrame | None = None
    ) -> tuple[pd.DataFrame, str]:
        """
        Retrieve live feature window. If `live_df` is explicitly passed, uses it.
        If `use_remote_hopsworks=True`, reads `weather_features` v2 from Hopsworks.
        Otherwise loads `merged_data.csv` as an explicitly labeled offline backup.
        """
        self._last_commit_provenance = None
        if live_df is not None:
            return live_df.copy(), "injected_dataframe"

        if self.use_remote_hopsworks:
            self._ensure_remote_hopsworks_connected()
            fs = self.feature_store

            fg = fs.get_feature_group(
                name=LIVE_FEATURES_FG_NAME, version=LIVE_FEATURES_FG_VERSION
            )
            if fg is None:
                raise RuntimeError(
                    f"Feature Group '{LIVE_FEATURES_FG_NAME}' v{LIVE_FEATURES_FG_VERSION} "
                    "not found in Hopsworks Feature Store."
                )
            self._last_commit_provenance = extract_hudi_commit_provenance(
                fg, post_fix_cutoff_utc=self.post_fix_cutoff_utc
            )
            df = fg.read()
            if df is None or len(df) == 0:
                raise RuntimeError(
                    f"Feature Group '{LIVE_FEATURES_FG_NAME}' v{LIVE_FEATURES_FG_VERSION} "
                    "returned 0 rows."
                )
            return df, f"hopsworks_feature_store:{LIVE_FEATURES_FG_NAME}_v{LIVE_FEATURES_FG_VERSION}"

        backup_csv = PROJECT_ROOT / "merged_data.csv"
        if not backup_csv.exists():
            raise FileNotFoundError(
                f"Offline feature file not found: {backup_csv}"
            )
        return pd.read_csv(backup_csv), "local_offline_backup:merged_data.csv"

    def _resolve_registry_artifact_dir(self, model_name: str, version: int) -> Path:
        """
        Resolve model artifact directory from remote Hopsworks Model Registry when
        `use_remote_hopsworks=True` (never falling back to local artifacts), or
        from local verified `registry_artifacts/<model_name>` in offline mode.
        """
        if self.use_remote_hopsworks:
            self._ensure_remote_hopsworks_connected()
            try:
                model_obj = self.model_registry.get_model(
                    name=model_name, version=version
                )
                if model_obj is None:
                    raise RuntimeError(
                        f"Model '{model_name}' version {version} not found in Hopsworks Model Registry."
                    )
                downloaded_path = model_obj.download()
                if not downloaded_path:
                    raise RuntimeError(
                        f"Model '{model_name}' version {version} download returned empty path."
                    )
                downloaded_dir = Path(downloaded_path)
                if not downloaded_dir.exists():
                    raise RuntimeError(
                        f"Downloaded artifact path does not exist for '{model_name}' v{version}: {downloaded_dir}"
                    )
                return downloaded_dir
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load model '{model_name}' version {version} from remote "
                    f"Hopsworks Model Registry: {exc}"
                ) from exc

        local_dir = self.registry_dir / model_name
        if not local_dir.exists():
            raise FileNotFoundError(
                f"Registry artifact directory not found for {model_name}: {local_dir}"
            )
        return local_dir

    def _load_registry_models(self) -> dict[str, Any]:
        if self._loaded_models:
            return self._loaded_models

        import tensorflow as tf

        if self.use_remote_hopsworks:
            self._ensure_remote_hopsworks_connected()
            for metric, config in ACTIVE_CHAMPION_CONTRACT.items():
                version, approval = resolve_registry_champion(self.model_registry, metric, config)
                self._serving_versions[config["registry_model"]] = version
                if approval:
                    self._serving_approvals[metric] = approval

        # 1. AQI LSTM
        aqi_dir = self._resolve_registry_artifact_dir("aqi_lstm", self._serving_versions.get("aqi_lstm", 1))
        aqi_model = tf.keras.models.load_model(aqi_dir / "lstm_aqi_final.keras")
        aqi_f_scaler = joblib.load(aqi_dir / "lstm_feature_scaler.pkl")
        aqi_t_scaler = joblib.load(aqi_dir / "lstm_target_scaler.pkl")

        # 2. SARIMAX weather models
        temp_sarimax = joblib.load(
            self._resolve_registry_artifact_dir("temperature_sarimax", self._serving_versions.get("temperature_sarimax", 2))
            / "temperature_sarimax.pkl"
        )
        hum_sarimax = joblib.load(
            self._resolve_registry_artifact_dir("humidity_sarimax", self._serving_versions.get("humidity_sarimax", 1))
            / "humidity_sarimax.pkl"
        )
        precip_sarimax = joblib.load(
            self._resolve_registry_artifact_dir("precipitation_sarimax", self._serving_versions.get("precipitation_sarimax", 1))
            / "precipitation_sarimax.pkl"
        )
        uv_sarimax = joblib.load(
            self._resolve_registry_artifact_dir("uv_sarimax", self._serving_versions.get("uv_sarimax", 1))
            / "uv_sarimax.pkl"
        )
        wind_sarimax = joblib.load(
            self._resolve_registry_artifact_dir("wind_speed_sarimax", self._serving_versions.get("wind_speed_sarimax", 1))
            / "wind_speed_sarimax.pkl"
        )

        # 3. Rain probability Random Forest (v1)
        rain_rf = joblib.load(
            self._resolve_registry_artifact_dir("rain_probability_rf", self._serving_versions.get("rain_probability_rf", 1))
            / "rain_classifier_rf.pkl"
        )

        # 4. Multi-target Weather LSTM (v1) — champion for Wind direction
        w_lstm_dir = self._resolve_registry_artifact_dir("weather_multimetric_lstm", self._serving_versions.get("weather_multimetric_lstm", 1))
        w_lstm_model = tf.keras.models.load_model(
            w_lstm_dir / "weather_multimetric_lstm.keras"
        )
        w_lstm_prep = joblib.load(w_lstm_dir / "weather_lstm_preprocessing.pkl")

        self._loaded_models = {
            "aqi_lstm": {
                "model": aqi_model,
                "x_scaler": aqi_f_scaler,
                "y_scaler": aqi_t_scaler,
                "features": AQI_LSTM_FEATURES,
            },
            "temperature_sarimax": temp_sarimax,
            "humidity_sarimax": hum_sarimax,
            "precipitation_sarimax": precip_sarimax,
            "uv_sarimax": uv_sarimax,
            "wind_speed_sarimax": wind_sarimax,
            "rain_probability_rf": rain_rf,
            "weather_multimetric_lstm": {
                "model": w_lstm_model,
                "prep": w_lstm_prep,
            },
        }
        return self._loaded_models

    @staticmethod
    def _predict_sarimax_single_step(artifact: dict[str, Any], latest_row: pd.DataFrame) -> float:
        features = artifact["features"]
        X_scaled = artifact["x_scaler"].transform(latest_row[features])
        pred_scaled = artifact["model"].get_forecast(steps=1, exog=X_scaled).predicted_mean
        pred_val = artifact["y_scaler"].inverse_transform(
            np.asarray(pred_scaled).reshape(-1, 1)
        ).ravel()[0]
        return float(pred_val)

    def generate_forecasts(
        self,
        run_id: str,
        raw_df: pd.DataFrame | None = None,
        as_of_timestamp: pd.Timestamp | str | None = None,
    ) -> tuple[dict[str, ForecastEntry], dict[str, Any], str]:
        """
        Produce 24-hour-ahead point forecasts for all 8 required metrics.
        Rejects future-dated rows (`timestamp > as_of_karachi.floor('h')`) and,
        in remote Hopsworks mode, enforces verified post-fix Hudi commit refresh
        windows (`floor('h')` ceiling, zero silent fallback if commit metadata is
        unavailable or if only legacy pre-fix commits exist). Validates a contiguous
        24-hour LSTM sequence and computes `target_timestamp = feature_timestamp + 24h`.
        Returns (forecasts_dict, latest_features_summary, feature_source).
        """
        selection, promotion, rain_meta = self.load_selection_and_promotion_metadata()
        models = self._load_registry_models()

        raw_features_df, feature_source = self.fetch_latest_raw_features(raw_df)
        reference_medians = dict(
            models["weather_multimetric_lstm"]["prep"].get("feature_medians", {})
        )

        as_of_karachi = (
            _current_karachi_hour()
            if as_of_timestamp is None
            else _normalize_to_karachi_naive(as_of_timestamp).floor("h")
        )
        commit_provenance = self._last_commit_provenance if raw_df is None else None

        transformed_all = transform_live_features_in_memory(
            raw_features_df, reference_medians=reference_medians
        )
        transformed_all = (
            transformed_all.drop_duplicates(subset=["timestamp"], keep="last")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        transformed_df, prov_audit = filter_verified_reference_rows(
            transformed_all,
            as_of_karachi=as_of_karachi,
            commit_provenance=commit_provenance,
        )

        if prov_audit.get("rejection_reason") == "commit_metadata_unavailable":
            detail = (commit_provenance or {}).get("error") or "unavailable"
            raise RuntimeError(
                f"Hopsworks Hudi commit metadata unavailable for {LIVE_FEATURES_FG_NAME} v{LIVE_FEATURES_FG_VERSION} "
                f"({detail}); refusing silent fallback that could admit legacy forecast-derived rows."
            )
        if prov_audit.get("rejection_reason") == "no_post_fix_ingestion_commits":
            raise ValueError(
                f"Hopsworks {LIVE_FEATURES_FG_NAME} v{LIVE_FEATURES_FG_VERSION} contains only legacy pre-fix "
                f"commits (0 post-fix commits after {(commit_provenance or {}).get('post_fix_cutoff_utc')}); "
                "refusing to generate operational forecasts from legacy forecast-derived rows."
            )

        excluded_future_rows = int(prov_audit["excluded_future_rows"])
        excluded_post_commit_legacy_rows = int(prov_audit["excluded_post_commit_legacy_rows"])
        excluded_pre_fix_legacy_rows = int(prov_audit["excluded_pre_fix_legacy_rows"])
        effective_ceiling = pd.to_datetime(prov_audit["effective_ceiling_karachi"])
        commit_ceiling_str = (
            commit_provenance.get("latest_post_fix_commit_karachi")
            if isinstance(commit_provenance, dict)
            else None
        )

        if len(transformed_df) < LSTM_SEQUENCE_LENGTH:
            raise ValueError(
                f"Insufficient verified post-fix feature rows at or before {effective_ceiling.isoformat()}: "
                f"found {len(transformed_df)}, require at least {LSTM_SEQUENCE_LENGTH} contiguous hourly rows "
                f"(excluded_future_rows={excluded_future_rows}, "
                f"excluded_post_commit_legacy_rows={excluded_post_commit_legacy_rows}, "
                f"excluded_pre_fix_legacy_rows={excluded_pre_fix_legacy_rows})."
            )

        schema_checks = validate_model_feature_schemas(transformed_df)
        if not all(schema_checks.values()):
            raise ValueError(
                f"Transformed feature schema validation failed: {schema_checks}"
            )

        seq_df = transformed_df.iloc[-LSTM_SEQUENCE_LENGTH:].copy()
        ts_diffs = seq_df["timestamp"].diff().dropna()
        if not (ts_diffs == pd.Timedelta(hours=1)).all():
            bad_steps = sorted({str(d) for d in ts_diffs[ts_diffs != pd.Timedelta(hours=1)]})
            raise ValueError(
                f"Trailing {LSTM_SEQUENCE_LENGTH}-hour input sequence is not contiguous hourly "
                f"(detected timestamp step(s): {bad_steps}); refusing forecast."
            )

        # Keep strictly eligible verified raw rows in state for downstream DriftAgent
        raw_filtered, _ = filter_verified_reference_rows(
            raw_features_df,
            as_of_karachi=as_of_karachi,
            commit_provenance=commit_provenance,
        )
        self._last_raw_features_df = raw_filtered

        latest_row_df = transformed_df.iloc[[-1]].copy()
        latest_row = transformed_df.iloc[-1]

        feature_ts = pd.to_datetime(latest_row["timestamp"])
        if feature_ts > as_of_karachi:
            raise ValueError(
                f"Refusing future-dated forecast origin {feature_ts.isoformat()} > {as_of_karachi.isoformat()}."
            )
        target_ts = feature_ts + pd.Timedelta(hours=FORECAST_HORIZON_HOURS)
        feature_ts_str = feature_ts.isoformat()
        target_ts_str = target_ts.isoformat()

        input_age_hours = round(
            max(0.0, (as_of_karachi - feature_ts).total_seconds() / 3600.0), 2
        )
        input_data_stale = bool(input_age_hours > STALE_INPUT_THRESHOLD_HOURS)
        shared_provenance_meta = {
            "origin_cutoff_karachi": effective_ceiling.isoformat(),
            "as_of_karachi": as_of_karachi.isoformat(),
            "feature_commit_karachi": commit_ceiling_str,
            "commit_metadata_verified": prov_audit["commit_metadata_verified"],
            "input_age_hours": input_age_hours,
            "input_data_stale": input_data_stale,
            "excluded_future_rows": excluded_future_rows,
            "excluded_post_commit_legacy_rows": excluded_post_commit_legacy_rows,
            "excluded_pre_fix_legacy_rows": excluded_pre_fix_legacy_rows,
            "contiguous_hourly_sequence_verified": True,
        }

        # 1. AQI 24h-ahead forecast via aqi_lstm v1
        aqi_bundle = models["aqi_lstm"]
        X_aqi_seq = aqi_bundle["x_scaler"].transform(
            seq_df[aqi_bundle["features"]].to_numpy()
        )
        X_aqi_seq = X_aqi_seq.reshape(1, LSTM_SEQUENCE_LENGTH, len(aqi_bundle["features"]))
        aqi_pred_scaled = aqi_bundle["model"].predict(X_aqi_seq, verbose=0).ravel()
        aqi_pred = float(
            max(
                0.0,
                aqi_bundle["y_scaler"]
                .inverse_transform(aqi_pred_scaled.reshape(-1, 1))
                .ravel()[0],
            )
        )

        # 2. Temperature 24h-ahead forecast via temperature_sarimax v2
        temp_pred = self._predict_sarimax_single_step(
            models["temperature_sarimax"], latest_row_df
        )

        # 3. Humidity 24h-ahead forecast via humidity_sarimax v1 (clamped to [0, 100]%)
        hum_pred = float(
            np.clip(
                self._predict_sarimax_single_step(
                    models["humidity_sarimax"], latest_row_df
                ),
                0.0,
                100.0,
            )
        )

        # 4. Precipitation (mm) 24h-ahead forecast via Naive baseline (selected on validation)
        # Note: The target at T+24h uses the current observation at T as its 24h-ago persistence baseline.
        precip_naive = float(max(0.0, float(latest_row["precipitation"])))
        precip_sarimax_comp = float(
            max(
                0.0,
                self._predict_sarimax_single_step(
                    models["precipitation_sarimax"], latest_row_df
                ),
            )
        )

        # 5. Rain probability 24h-ahead forecast via rain_probability_rf v1
        rain_rf = models["rain_probability_rf"]
        rain_features = list(rain_rf.feature_names_in_)
        rain_prob = float(
            np.clip(rain_rf.predict_proba(latest_row_df[rain_features])[0, 1], 0.0, 1.0)
        )
        monsoon_threshold = float(rain_meta.get("threshold", 0.15))
        registered_threshold = 0.05
        rain_approval = self._serving_approvals.get("Rain probability")
        if rain_approval:
            registered_threshold = float(rain_approval["probability_threshold"])
        naive_rain_24h = int(float(latest_row["precipitation"]) > 0.1)

        # 6. UV Index 24h-ahead forecast via Naive baseline (selected on validation)
        uv_naive = float(max(0.0, float(latest_row["uv_index"])))
        uv_sarimax_comp = float(
            max(
                0.0,
                self._predict_sarimax_single_step(models["uv_sarimax"], latest_row_df),
            )
        )

        # 7. Wind speed 24h-ahead forecast via Naive baseline (selected on validation)
        #    Note: `wind_speed_10m` is converted to km/h in feature_adapter for trained ML
        #    models, while operational Wind speed outputs and AlertAgent thresholds stay in m/s.
        if "wind_speed" in latest_row.index and pd.notna(latest_row["wind_speed"]):
            wind_speed_naive = float(max(0.0, float(latest_row["wind_speed"])))
        else:
            wind_speed_naive = float(max(0.0, float(latest_row["wind_speed_10m"]) / MS_TO_KMH))
        wind_speed_sarimax_comp_kmh = float(
            max(
                0.0,
                self._predict_sarimax_single_step(
                    models["wind_speed_sarimax"], latest_row_df
                ),
            )
        )
        wind_speed_sarimax_comp = wind_speed_sarimax_comp_kmh / MS_TO_KMH

        # 8. Wind direction 24h-ahead forecast via weather_multimetric_lstm v1
        w_lstm = models["weather_multimetric_lstm"]["model"]
        w_prep = models["weather_multimetric_lstm"]["prep"]
        w_features = w_prep["features"]
        w_targets = w_prep["targets"]
        X_w_seq = w_prep["x_scaler"].transform(seq_df[w_features])
        X_w_seq = X_w_seq.reshape(1, LSTM_SEQUENCE_LENGTH, len(w_features))
        w_pred_scaled = w_lstm.predict(X_w_seq, verbose=0)
        w_pred = w_prep["y_scaler"].inverse_transform(w_pred_scaled)[0]

        sin_idx = w_targets.index("target_wind_direction_sin_24h")
        cos_idx = w_targets.index("target_wind_direction_cos_24h")
        pred_sin = float(w_pred[sin_idx])
        pred_cos = float(w_pred[cos_idx])
        wind_dir_deg = float(np.degrees(np.arctan2(pred_sin, pred_cos)) % 360.0)
        wind_dir_compass = degrees_to_compass(wind_dir_deg)
        naive_wind_dir_deg = float(latest_row["wind_direction_10m"]) % 360.0

        forecasts: dict[str, ForecastEntry] = {
            "AQI": {
                "run_id": run_id,
                "metric": "AQI",
                "forecast_value": round(aqi_pred, 4),
                "unit": "US AQI",
                "feature_timestamp": feature_ts_str,
                "target_timestamp": target_ts_str,
                "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
                "model_name": "aqi_lstm",
                "model_version": "1",
                "model_family": "deep_learning_lstm",
                "promotion_candidate": bool(selection["AQI"]["promotion_candidate"]),
                "selection_status": promotion["AQI"]["status"],
                "metadata": {
                    "validation_RMSE": selection["AQI"]["validation_RMSE"],
                    "current_observed_value": float(latest_row["us_aqi"]),
                },
            },
            "Temperature": {
                "run_id": run_id,
                "metric": "Temperature",
                "forecast_value": round(temp_pred, 4),
                "unit": "°C",
                "feature_timestamp": feature_ts_str,
                "target_timestamp": target_ts_str,
                "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
                "model_name": "temperature_sarimax",
                "model_version": "2",
                "model_family": "statistical_sarimax",
                "promotion_candidate": bool(selection["Temperature"]["promotion_candidate"]),
                "selection_status": promotion["Temperature"]["status"],
                "metadata": {
                    "validation_RMSE": selection["Temperature"]["validation_RMSE"],
                    "current_observed_value": float(latest_row["temperature_2m"]),
                },
            },
            "Humidity": {
                "run_id": run_id,
                "metric": "Humidity",
                "forecast_value": round(hum_pred, 4),
                "unit": "%",
                "feature_timestamp": feature_ts_str,
                "target_timestamp": target_ts_str,
                "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
                "model_name": "humidity_sarimax",
                "model_version": "1",
                "model_family": "statistical_sarimax",
                "promotion_candidate": bool(selection["Humidity"]["promotion_candidate"]),
                "selection_status": promotion["Humidity"]["status"],
                "metadata": {
                    "validation_RMSE": selection["Humidity"]["validation_RMSE"],
                    "current_observed_value": float(latest_row["relative_humidity_2m"]),
                },
            },
            "Precipitation": {
                "run_id": run_id,
                "metric": "Precipitation",
                "forecast_value": round(precip_naive, 4),
                "unit": "mm",
                "feature_timestamp": feature_ts_str,
                "target_timestamp": target_ts_str,
                "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
                "model_name": "naive_baseline_24h",
                "model_version": "baseline",
                "model_family": "naive_persistence_24h",
                "promotion_candidate": False,
                "selection_status": promotion["Precipitation"]["status"],
                "metadata": {
                    "validation_RMSE": selection["Precipitation"]["validation_RMSE"],
                    "current_observed_value": precip_naive,
                    "registered_comparison_model": "precipitation_sarimax_v1",
                    "comparison_model_prediction": round(precip_sarimax_comp, 4),
                    "note": "Naive 24h persistence selected on validation; comparison model not promoted.",
                },
            },
            "Rain probability": {
                "run_id": run_id,
                "metric": "Rain probability",
                "forecast_value": round(rain_prob, 4),
                "unit": "probability",
                "feature_timestamp": feature_ts_str,
                "target_timestamp": target_ts_str,
                "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
                "model_name": "rain_probability_rf",
                "model_version": "1",
                "model_family": "classical_ml_random_forest",
                "promotion_candidate": False,
                "selection_status": promotion["Rain probability"]["status"],
                "metadata": {
                    "forecast_percentage": round(rain_prob * 100.0, 2),
                    "monsoon_validated_threshold": monsoon_threshold,
                    "registered_incumbent_threshold": registered_threshold,
                    "rain_predicted_at_monsoon_threshold": bool(rain_prob >= monsoon_threshold),
                    "rain_predicted_at_registered_threshold": bool(rain_prob >= registered_threshold),
                    "naive_24h_rain_occurrence": naive_rain_24h,
                    "validation_PR_AUC": selection["Rain probability"]["validation_PR_AUC"],
                    "validation_RMSE": selection["Rain probability"]["validation_RMSE"],
                },
            },
            "UV": {
                "run_id": run_id,
                "metric": "UV",
                "forecast_value": round(uv_naive, 4),
                "unit": "UV Index",
                "feature_timestamp": feature_ts_str,
                "target_timestamp": target_ts_str,
                "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
                "model_name": "naive_baseline_24h",
                "model_version": "baseline",
                "model_family": "naive_persistence_24h",
                "promotion_candidate": False,
                "selection_status": promotion["UV"]["status"],
                "metadata": {
                    "validation_RMSE": selection["UV"]["validation_RMSE"],
                    "current_observed_value": uv_naive,
                    "registered_comparison_model": "uv_sarimax_v1",
                    "comparison_model_prediction": round(uv_sarimax_comp, 4),
                    "note": "Naive 24h persistence selected on validation; comparison model not promoted.",
                },
            },
            "Wind speed": {
                "run_id": run_id,
                "metric": "Wind speed",
                "forecast_value": round(wind_speed_naive, 4),
                "unit": "m/s",
                "feature_timestamp": feature_ts_str,
                "target_timestamp": target_ts_str,
                "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
                "model_name": "naive_baseline_24h",
                "model_version": "baseline",
                "model_family": "naive_persistence_24h",
                "promotion_candidate": False,
                "selection_status": promotion["Wind speed"]["status"],
                "metadata": {
                    "validation_RMSE": selection["Wind speed"]["validation_RMSE"],
                    "validation_RMSE_unit": "km/h",
                    "current_observed_value": wind_speed_naive,
                    "current_observed_kmh": round(float(latest_row["wind_speed_10m"]), 4),
                    "registered_comparison_model": "wind_speed_sarimax_v1",
                    "comparison_model_prediction": round(wind_speed_sarimax_comp, 4),
                    "comparison_model_prediction_kmh": round(wind_speed_sarimax_comp_kmh, 4),
                    "note": "Naive 24h persistence selected on validation; comparison model not promoted.",
                },
            },
            "Wind direction": {
                "run_id": run_id,
                "metric": "Wind direction",
                "forecast_value": round(wind_dir_deg, 2),
                "unit": "degrees",
                "feature_timestamp": feature_ts_str,
                "target_timestamp": target_ts_str,
                "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
                "model_name": "weather_multimetric_lstm",
                "model_version": "1",
                "model_family": "deep_learning_lstm",
                "promotion_candidate": bool(selection["Wind direction"]["promotion_candidate"]),
                "selection_status": promotion["Wind direction"]["status"],
                "metadata": {
                    "compass_direction": wind_dir_compass,
                    "predicted_sin": round(pred_sin, 4),
                    "predicted_cos": round(pred_cos, 4),
                    "validation_vector_RMSE": selection["Wind direction"]["validation_RMSE"],
                    "current_observed_degrees": round(naive_wind_dir_deg, 2),
                    "current_observed_compass": degrees_to_compass(naive_wind_dir_deg),
                },
            },
        }

        promoted_baseline_predictions = {
            "Precipitation": precip_sarimax_comp,
            "UV": uv_sarimax_comp,
            "Wind speed": wind_speed_sarimax_comp,
        }
        for metric_name, entry in forecasts.items():
            entry_meta = dict(entry.get("metadata") or {})
            approval = self._serving_approvals.get(metric_name)
            if approval:
                entry["model_version"] = str(approval["version"])
                entry["selection_status"] = "VALIDATION_PROMOTED"
                entry_meta["promoted_validation_rmse"] = approval["validation_rmse"]
                entry_meta["validation_RMSE"] = approval["validation_rmse"]
                if metric_name in promoted_baseline_predictions:
                    entry["forecast_value"] = round(promoted_baseline_predictions[metric_name], 4)
                    entry["model_name"] = approval["model_name"]
                    entry["model_family"] = "statistical_sarimax"
                    entry_meta.pop("note", None)
                    entry_meta.pop("registered_comparison_model", None)
            entry_meta.update(shared_provenance_meta)
            entry_meta["data_provenance"] = METRIC_DATA_PROVENANCE.get(
                metric_name, "historical_reference_data"
            )
            entry["metadata"] = entry_meta

        summary = {
            "feature_timestamp": feature_ts_str,
            "target_timestamp": target_ts_str,
            "window_rows_transformed": int(len(transformed_df)),
            "schema_checks": schema_checks,
            "as_of_karachi": as_of_karachi.isoformat(),
            "origin_cutoff_karachi": effective_ceiling.isoformat(),
            "feature_commit_karachi": commit_ceiling_str,
            "commit_provenance": commit_provenance,
            "commit_metadata_verified": prov_audit["commit_metadata_verified"],
            "input_age_hours": input_age_hours,
            "input_data_stale": input_data_stale,
            "excluded_future_rows": excluded_future_rows,
            "excluded_post_commit_legacy_rows": excluded_post_commit_legacy_rows,
            "excluded_pre_fix_legacy_rows": excluded_pre_fix_legacy_rows,
            "contiguous_hourly_sequence_verified": True,
            "latest_observations": {
                "us_aqi": float(latest_row["us_aqi"]),
                "pm2_5": float(latest_row["pm2_5"]),
                "pm10": float(latest_row["pm10"]),
                "temperature_2m": float(latest_row["temperature_2m"]),
                "relative_humidity_2m": float(latest_row["relative_humidity_2m"]),
                "pressure_msl": float(latest_row["pressure_msl"]),
                "wind_speed_ms": wind_speed_naive,
                "wind_speed_10m": float(latest_row["wind_speed_10m"]),
                "wind_direction_10m": float(latest_row["wind_direction_10m"]),
                "precipitation": float(latest_row["precipitation"]),
                "uv_index": float(latest_row["uv_index"]),
            },
        }
        return forecasts, summary, feature_source

    def run_node(
        self,
        state: AgentWeatherState,
        raw_df: pd.DataFrame | None = None,
    ) -> AgentWeatherState:
        """LangGraph node entrypoint for the Forecast Agent."""
        run_id = state.get("run_id", "run_default")
        node_statuses = dict(state.get("node_statuses", {}))
        errors = list(state.get("errors", []))
        ledger_entries = list(state.get("forecast_ledger_entries", []))

        try:
            forecasts, summary, feature_source = self.generate_forecasts(
                run_id=run_id, raw_df=raw_df
            )
            new_entries = list(forecasts.values())
            expected = os.getenv("EXPECTED_FORECAST_HOUR")
            if expected:
                locked = _normalize_to_karachi_naive(expected)
                if not new_entries or any(
                    _normalize_to_karachi_naive(entry.get("feature_timestamp")) != locked
                    for entry in new_entries
                ):
                    raise ForecastOriginMismatch(
                        f"Forecast origin differs from locked hour {expected}. Refusing publication."
                    )
            persist_result = self.ledger_store.record_forecasts(new_entries)
            ledger_entries.extend(new_entries)

            remote_err = persist_result.get("remote", {}).get("error")
            if remote_err:
                err_msg = f"ForecastAgent remote write error: {remote_err}"
                errors.append(err_msg)
                node_status = "FAILED_REMOTE_WRITE"
            else:
                node_status = "SUCCESS"

            node_statuses["forecast_agent"] = node_status
            exec_log = list(state.get("agent_execution_log", []))
            exec_log.append(
                {
                    "agent": "forecast_agent",
                    "status": node_status,
                    "feature_timestamp": summary["feature_timestamp"],
                    "target_timestamp": summary["target_timestamp"],
                    "metrics_forecasted": len(forecasts),
                }
            )

            return {
                **state,
                "feature_source": feature_source,
                "feature_timestamp": summary["feature_timestamp"],
                "target_timestamp": summary["target_timestamp"],
                "live_features_df": self._last_raw_features_df,
                "latest_features": summary["latest_observations"],
                "latest_features_summary": summary,
                "forecasts": forecasts,
                "forecast_list": new_entries,
                "forecast_status": node_status,
                "forecast_ledger_entries": ledger_entries,
                "node_statuses": node_statuses,
                "agent_execution_log": exec_log,
                "errors": errors,
            }
        except ForecastOriginMismatch:
            raise
        except Exception as exc:
            err_msg = f"ForecastAgent error: {exc}"
            errors.append(err_msg)
            node_statuses["forecast_agent"] = "FAILED"
            exec_log = list(state.get("agent_execution_log", []))
            exec_log.append(
                {"agent": "forecast_agent", "status": "FAILED", "error": err_msg}
            )
            return {
                **state,
                "forecasts": {},
                "forecast_list": [],
                "forecast_status": "FAILED",
                "node_statuses": node_statuses,
                "agent_execution_log": exec_log,
                "errors": errors,
            }
