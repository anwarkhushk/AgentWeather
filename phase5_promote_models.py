import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from model_promotion import should_promote

PROJECT_ROOT = Path(__file__).resolve().parent
IMPROVEMENT_EPSILON = 1e-6

AQI_LSTM_FEATURES = [
    "us_aqi",
    "pm2_5",
    "pm10",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "aqi_lag_24",
    "aqi_rolling_mean_24h",
]

WEATHER_SARIMAX_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "wind_speed_10m",
    "precipitation",
    "uv_index",
    "wind_direction_sin",
    "wind_direction_cos",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

# Authoritative Phase 4 ForecastAgent pinned champion / comparison contract.
# Matches ForecastAgent._load_registry_models() and multimetric_results/promotion_review.json.
ACTIVE_CHAMPION_CONTRACT: dict[str, dict[str, Any]] = {
    "AQI": {
        "registry_model": "aqi_lstm",
        "registry_version": 1,
        "compatible_family": "LSTM",
        "framework": "tensorflow",
        "current_status": "EXISTING_CHAMPION",
        "evaluation_metric": "RMSE",
        "direction": "lower",
        "target_column": "target_aqi_24h",
    },
    "Temperature": {
        "registry_model": "temperature_sarimax",
        "registry_version": 2,
        "compatible_family": "SARIMAX",
        "framework": "python",
        "current_status": "EXISTING_CHAMPION",
        "evaluation_metric": "RMSE",
        "direction": "lower",
        "target_column": "target_temperature_24h",
    },
    "Humidity": {
        "registry_model": "humidity_sarimax",
        "registry_version": 1,
        "compatible_family": "SARIMAX",
        "framework": "python",
        "current_status": "EXISTING_CHAMPION",
        "evaluation_metric": "RMSE",
        "direction": "lower",
        "target_column": "target_humidity_24h",
    },
    "Precipitation": {
        "registry_model": "precipitation_sarimax",
        "registry_version": 1,
        "compatible_family": "SARIMAX",
        "framework": "python",
        "current_status": "RETAIN_BASELINE",
        "evaluation_metric": "RMSE",
        "direction": "lower",
        "target_column": "target_precipitation_24h",
    },
    "UV": {
        "registry_model": "uv_sarimax",
        "registry_version": 1,
        "compatible_family": "SARIMAX",
        "framework": "python",
        "current_status": "RETAIN_BASELINE",
        "evaluation_metric": "RMSE",
        "direction": "lower",
        "target_column": "target_uv_24h",
    },
    "Wind speed": {
        "registry_model": "wind_speed_sarimax",
        "registry_version": 1,
        "compatible_family": "SARIMAX",
        "framework": "python",
        "current_status": "RETAIN_BASELINE",
        "evaluation_metric": "RMSE",
        "direction": "lower",
        "target_column": "target_wind_speed_24h",
    },
    "Wind direction": {
        "registry_model": "weather_multimetric_lstm",
        "registry_version": 1,
        "compatible_family": "LSTM",
        "framework": "tensorflow",
        "current_status": "EXISTING_CHAMPION",
        "evaluation_metric": "vector_RMSE",
        "direction": "lower",
        "target_column": "target_wind_direction_sin_cos_24h",
    },
    "Rain probability": {
        "registry_model": "rain_probability_rf",
        "registry_version": 1,
        "compatible_family": "Random Forest",
        "framework": "sklearn",
        "current_status": "EXISTING_CHAMPION",
        "evaluation_metric": "F1",
        "direction": "higher",
        "target_column": "target_rain_probability_24h",
    },
}


def compute_vector_rmse(sin_rmse: float, cos_rmse: float) -> float:
    """
    Compute 2D unit-vector RMSE for Wind direction:
    RMSE_vector = sqrt((RMSE_sin^2 + RMSE_cos^2) / 2).
    Used identically for candidate, incumbent, and naive baseline.
    """
    return float(np.sqrt((float(sin_rmse) ** 2 + float(cos_rmse) ** 2) / 2.0))


def verify_file_freshness(
    path: Path,
    run_start_epoch: float | None = None,
) -> tuple[bool, str]:
    """
    Verify that a validation output or model artifact file exists, is non-empty,
    and (when run_start_epoch is provided) was modified during the current run.
    """
    if not path.exists():
        return False, f"File not found: {path}"
    stat = path.stat()
    if stat.st_size == 0:
        return False, f"File is empty (0 bytes): {path}"
    if run_start_epoch is not None and stat.st_mtime < float(run_start_epoch):
        return (
            False,
            f"Stale file detected ({path.name}): mtime={stat.st_mtime:.3f} < run_start_epoch={float(run_start_epoch):.3f}",
        )
    return True, "fresh"


def compute_fresh_weather_naive_baselines(
    multimetric_train_df: pd.DataFrame,
) -> dict[str, float]:
    """
    Compute 24-hour persistence Naive Baseline validation RMSEs directly on the
    chronological validation split (final 20% of multi-metric training data).
    Uses the identical 2D vector RMSE formula for Wind direction.
    """
    split_idx = int(len(multimetric_train_df) * 0.8)
    val_df = multimetric_train_df.iloc[split_idx:]
    if len(val_df) == 0:
        raise ValueError("Multi-metric validation split is empty.")

    scalar_pairs = {
        "Temperature": ("temperature_2m", "target_temperature_24h"),
        "Humidity": ("relative_humidity_2m", "target_humidity_24h"),
        "Precipitation": ("precipitation", "target_precipitation_24h"),
        "UV": ("uv_index", "target_uv_24h"),
        "Wind speed": ("wind_speed_10m", "target_wind_speed_24h"),
    }
    baselines: dict[str, float] = {}
    for metric, (feat_col, targ_col) in scalar_pairs.items():
        baselines[metric] = float(
            np.sqrt(mean_squared_error(val_df[targ_col], val_df[feat_col]))
        )

    sin_rmse_naive = float(
        np.sqrt(
            mean_squared_error(
                val_df["target_wind_direction_sin_24h"],
                val_df["wind_direction_sin"],
            )
        )
    )
    cos_rmse_naive = float(
        np.sqrt(
            mean_squared_error(
                val_df["target_wind_direction_cos_24h"],
                val_df["wind_direction_cos"],
            )
        )
    )
    baselines["Wind direction"] = compute_vector_rmse(sin_rmse_naive, cos_rmse_naive)
    return baselines


def resolve_active_champion_contract(
    root_dir: Path = PROJECT_ROOT,
) -> dict[str, dict[str, Any]]:
    """
    Load the active pinned (model_name, version) contract from
    multimetric_results/promotion_review.json and cross-check it against
    ACTIVE_CHAMPION_CONTRACT (matching ForecastAgent._load_registry_models()).
    """
    contract = {k: dict(v) for k, v in ACTIVE_CHAMPION_CONTRACT.items()}
    promo_path = root_dir / "multimetric_results" / "promotion_review.json"
    if not promo_path.exists():
        return contract

    try:
        promo_data = json.loads(promo_path.read_text(encoding="utf-8"))
    except Exception:
        return contract

    for metric, cfg in contract.items():
        entry = promo_data.get(metric, {})
        if not isinstance(entry, dict):
            continue
        reg_model = entry.get("registry_model") or entry.get(
            "registered_comparison_model"
        )
        reg_ver = entry.get("registry_version") or entry.get(
            "registered_comparison_version"
        )
        if reg_model:
            cfg["registry_model"] = str(reg_model)
        if reg_ver is not None:
            cfg["registry_version"] = int(reg_ver)
        if entry.get("status"):
            cfg["current_status"] = str(entry["status"])

    return contract


def fetch_incumbent_validation_score(
    metric: str,
    registry_model: str,
    registry_version: int,
    model_registry: Any,
    rain_candidate_data: dict[str, Any] | None = None,
) -> tuple[float | None, str]:
    """
    Retrieve the incumbent validation score for the exact pinned
    (registry_model, registry_version) used by ForecastAgent.
    Never assumes the highest version in the registry is the active champion.
    Fails safely (returns None) if the pinned version or its validation score
    cannot be reliably retrieved.
    """
    if model_registry is None:
        return None, "Model Registry client is unavailable."

    try:
        model_obj = model_registry.get_model(
            name=registry_model, version=int(registry_version)
        )
    except Exception as exc:
        return (
            None,
            f"Failed to query Hopsworks Model Registry for {registry_model} v{registry_version}: {exc}",
        )

    if model_obj is None:
        return (
            None,
            f"Pinned champion {registry_model} v{registry_version} not found in Hopsworks Model Registry.",
        )

    training_metrics = getattr(model_obj, "training_metrics", None)
    if not isinstance(training_metrics, dict):
        training_metrics = {}

    downloaded_metadata: dict[str, Any] = {}
    download_fn = getattr(model_obj, "download", None)

    def _load_downloaded_metadata() -> dict[str, Any]:
        nonlocal downloaded_metadata
        if downloaded_metadata:
            return downloaded_metadata
        if not callable(download_fn):
            return {}
        try:
            dl_path = download_fn()
            if dl_path and Path(dl_path).exists():
                meta_file = Path(dl_path) / "metadata.json"
                if meta_file.exists():
                    downloaded_metadata = json.loads(
                        meta_file.read_text(encoding="utf-8")
                    )
        except Exception:
            downloaded_metadata = {}
        return downloaded_metadata

    if metric in ("AQI", "Temperature", "Humidity", "Precipitation", "UV", "Wind speed"):
        raw_rmse = training_metrics.get("RMSE")
        if raw_rmse is None:
            meta = _load_downloaded_metadata()
            val_meta = meta.get("validation_metrics", {})
            if isinstance(val_meta, dict):
                raw_rmse = val_meta.get("RMSE")
        try:
            score = float(raw_rmse)
            if np.isfinite(score):
                return score, f"hopsworks_model_registry:{registry_model}_v{registry_version}"
        except (TypeError, ValueError):
            pass
        return (
            None,
            f"Missing numeric validation RMSE for {registry_model} v{registry_version}.",
        )

    if metric == "Wind direction":
        sin_rmse = training_metrics.get("wind_direction_sin_RMSE")
        cos_rmse = training_metrics.get("wind_direction_cos_RMSE")
        if sin_rmse is None or cos_rmse is None:
            meta = _load_downloaded_metadata()
            target_val = meta.get("target_validation_metrics", {})
            val_flat = meta.get("validation_metrics", {})
            if isinstance(target_val, dict):
                sin_rmse = sin_rmse or target_val.get("wind_direction_sin", {}).get("RMSE")
                cos_rmse = cos_rmse or target_val.get("wind_direction_cos", {}).get("RMSE")
            if isinstance(val_flat, dict):
                sin_rmse = sin_rmse or val_flat.get("wind_direction_sin_RMSE")
                cos_rmse = cos_rmse or val_flat.get("wind_direction_cos_RMSE")
        try:
            sin_val = float(sin_rmse)
            cos_val = float(cos_rmse)
            if np.isfinite(sin_val) and np.isfinite(cos_val):
                vec_rmse = compute_vector_rmse(sin_val, cos_val)
                return (
                    vec_rmse,
                    f"hopsworks_model_registry:{registry_model}_v{registry_version}",
                )
        except (TypeError, ValueError):
            pass
        return (
            None,
            f"Missing sin/cos validation RMSE components for {registry_model} v{registry_version}.",
        )

    if metric == "Rain probability":
        # Verify the pinned model exists and has valid metadata/threshold in Hopsworks,
        # then retrieve the same-protocol monsoon validation F1 score for that incumbent threshold.
        meta = _load_downloaded_metadata()
        reg_threshold = meta.get("probability_threshold")
        if reg_threshold is None and "F1" in training_metrics:
            try:
                f1_direct = float(training_metrics["F1"])
                if np.isfinite(f1_direct):
                    return (
                        f1_direct,
                        f"hopsworks_model_registry:{registry_model}_v{registry_version}",
                    )
            except (TypeError, ValueError):
                pass

        if reg_threshold is None:
            return (
                None,
                f"Could not verify probability_threshold from {registry_model} v{registry_version} metadata.json.",
            )

        if isinstance(rain_candidate_data, dict):
            same_proto = rain_candidate_data.get("same_protocol_comparison", {})
            thresh_key = f"incumbent_threshold_{float(reg_threshold):.2f}"
            inc_entry = same_proto.get(thresh_key) or rain_candidate_data.get(
                "incumbent_validation_metrics"
            )
            if isinstance(inc_entry, dict) and inc_entry.get("f1") is not None:
                try:
                    f1_val = float(inc_entry["f1"])
                    if np.isfinite(f1_val):
                        return (
                            f1_val,
                            f"hopsworks_model_registry:{registry_model}_v{registry_version}@threshold={reg_threshold}",
                        )
                except (TypeError, ValueError):
                    pass

        return (
            None,
            f"Missing comparable monsoon validation F1 for {registry_model} v{registry_version}.",
        )

    return None, f"Unsupported metric: {metric}"


def load_fresh_candidates_and_baselines(
    root_dir: Path = PROJECT_ROOT,
    run_start_epoch: float | None = None,
    multimetric_train_df: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Load freshly generated candidate validation scores and 24-hour Naive Baseline
    scores across all 8 required forecast metrics, verifying file freshness.
    Does not modify or overwrite any existing validation comparison files.
    """
    aqi_comp_path = root_dir / "validation_model_comparison.csv"
    rf_comp_path = root_dir / "multimetric_results" / "rf_metrics_comparison.csv"
    sarimax_comp_path = root_dir / "multimetric_results" / "sarimax_weather_metrics.csv"
    lstm_comp_path = root_dir / "multimetric_results" / "lstm_validation_metrics.csv"
    rain_comp_path = (
        root_dir / "multimetric_results" / "rain_classifier_monsoon_candidate.json"
    )
    mm_train_csv = root_dir / "multi_metric_training_data.csv"

    extracted: dict[str, dict[str, Any]] = {}

    # 1. AQI from validation_model_comparison.csv
    ok_aqi, msg_aqi = verify_file_freshness(aqi_comp_path, run_start_epoch)
    if not ok_aqi:
        extracted["AQI"] = {"fresh": False, "error": msg_aqi}
    else:
        aqi_df = pd.read_csv(aqi_comp_path)
        naive_rows = aqi_df[aqi_df["Model"] == "Naive Baseline"]
        ml_rows = aqi_df[aqi_df["Model"] != "Naive Baseline"]
        if len(naive_rows) == 0 or len(ml_rows) == 0:
            extracted["AQI"] = {
                "fresh": False,
                "error": "validation_model_comparison.csv missing Naive Baseline or ML rows.",
            }
        else:
            best_ml = ml_rows.loc[ml_rows["RMSE"].idxmin()]
            cand_family = str(best_ml["Model"])
            artifact_map = {
                "LSTM": [
                    root_dir / "lstm_aqi_final.keras",
                    root_dir / "lstm_feature_scaler.pkl",
                    root_dir / "lstm_target_scaler.pkl",
                ],
                "Random Forest": [root_dir / "random_forest_aqi_final.pkl"],
                "SARIMAX": [
                    root_dir / "sarimax_aqi_final.pkl",
                    root_dir / "sarimax_feature_scaler.pkl",
                    root_dir / "sarimax_target_scaler.pkl",
                ],
            }
            cand_files = artifact_map.get(cand_family, [])
            art_checks = [
                verify_file_freshness(p, run_start_epoch) for p in cand_files
            ]
            if not cand_files or not all(ok for ok, _ in art_checks):
                failed_reasons = [m for ok, m in art_checks if not ok]
                extracted["AQI"] = {
                    "fresh": False,
                    "error": "; ".join(failed_reasons) or f"Unmapped AQI family {cand_family}",
                }
            else:
                extracted["AQI"] = {
                    "fresh": True,
                    "candidate_family": cand_family,
                    "candidate_score": float(best_ml["RMSE"]),
                    "candidate_mae": float(best_ml["MAE"]),
                    "candidate_r2": float(best_ml["R2"]),
                    "candidate_source": "validation_model_comparison.csv (compare_validations.py)",
                    "naive_baseline_score": float(naive_rows.iloc[0]["RMSE"]),
                    "naive_baseline_source": "validation_model_comparison.csv (Naive Baseline row)",
                    "artifact_files": cand_files,
                    "all_candidates": {
                        str(r["Model"]): float(r["RMSE"])
                        for _, r in ml_rows.iterrows()
                    },
                }

    # 2. Load multi-metric validation files + compute fresh 24h Naive Baselines
    mm_files_checks = {
        "RF": verify_file_freshness(rf_comp_path, run_start_epoch),
        "SARIMAX": verify_file_freshness(sarimax_comp_path, run_start_epoch),
        "LSTM": verify_file_freshness(lstm_comp_path, run_start_epoch),
    }

    if multimetric_train_df is None:
        if not mm_train_csv.exists():
            for m in (
                "Temperature",
                "Humidity",
                "Precipitation",
                "UV",
                "Wind speed",
                "Wind direction",
            ):
                extracted[m] = {
                    "fresh": False,
                    "error": f"Missing training dataset for baseline computation: {mm_train_csv}",
                }
            weather_baselines: dict[str, float] = {}
        else:
            multimetric_train_df = pd.read_csv(mm_train_csv)
            weather_baselines = compute_fresh_weather_naive_baselines(
                multimetric_train_df
            )
    else:
        weather_baselines = compute_fresh_weather_naive_baselines(multimetric_train_df)

    if weather_baselines:
        if not all(ok for ok, _ in mm_files_checks.values()):
            err_str = "; ".join(
                f"{k}: {msg}" for k, (ok, msg) in mm_files_checks.items() if not ok
            )
            for m in (
                "Temperature",
                "Humidity",
                "Precipitation",
                "UV",
                "Wind speed",
                "Wind direction",
            ):
                extracted[m] = {"fresh": False, "error": err_str}
        else:
            rf_df = pd.read_csv(rf_comp_path).set_index("target")
            sarimax_df = pd.read_csv(sarimax_comp_path).set_index("Metric")
            lstm_df = pd.read_csv(lstm_comp_path).set_index("target")

            scalar_targets = {
                "Temperature": ("target_temperature_24h", "temperature"),
                "Humidity": ("target_humidity_24h", "humidity"),
                "Precipitation": ("target_precipitation_24h", "precipitation"),
                "UV": ("target_uv_24h", "uv"),
                "Wind speed": ("target_wind_speed_24h", "wind_speed"),
            }

            for metric, (targ_col, slug) in scalar_targets.items():
                cand_scores = {
                    "SARIMAX": float(sarimax_df.loc[metric, "Validation_RMSE"]),
                    "RF": float(rf_df.loc[targ_col, "validation_rmse"]),
                    "LSTM": float(lstm_df.loc[targ_col, "validation_rmse"]),
                }
                cand_maes = {
                    "SARIMAX": float(sarimax_df.loc[metric, "Validation_MAE"]),
                    "RF": float(rf_df.loc[targ_col, "validation_mae"]),
                    "LSTM": float(lstm_df.loc[targ_col, "validation_mae"]),
                }
                best_family = min(cand_scores.keys(), key=lambda k: cand_scores[k])
                family_files = {
                    "SARIMAX": [
                        root_dir / "multimetric_models" / f"{slug}_sarimax.pkl"
                    ],
                    "RF": [root_dir / "multimetric_models" / f"{slug}_rf.pkl"],
                    "LSTM": [
                        root_dir
                        / "multimetric_models"
                        / "weather_multimetric_lstm.keras",
                        root_dir
                        / "multimetric_models"
                        / "weather_lstm_preprocessing.pkl",
                    ],
                }[best_family]

                art_checks = [
                    verify_file_freshness(p, run_start_epoch) for p in family_files
                ]
                if not all(ok for ok, _ in art_checks):
                    extracted[metric] = {
                        "fresh": False,
                        "error": "; ".join(m for ok, m in art_checks if not ok),
                    }
                else:
                    cand_src_map = {
                        "SARIMAX": f"multimetric_results/sarimax_weather_metrics.csv (Metric={metric})",
                        "RF": f"multimetric_results/rf_metrics_comparison.csv (target={targ_col})",
                        "LSTM": f"multimetric_results/lstm_validation_metrics.csv (target={targ_col})",
                    }
                    extracted[metric] = {
                        "fresh": True,
                        "candidate_family": best_family,
                        "candidate_score": cand_scores[best_family],
                        "candidate_mae": cand_maes[best_family],
                        "candidate_source": cand_src_map[best_family],
                        "naive_baseline_score": weather_baselines[metric],
                        "naive_baseline_source": "compute_fresh_weather_naive_baselines(multi_metric_training_data.csv[80%:])",
                        "artifact_files": family_files,
                        "all_candidates": cand_scores,
                    }

            # Wind direction using identical 2D vector RMSE formula
            lstm_sin_rmse = float(
                lstm_df.loc["target_wind_direction_sin_24h", "validation_rmse"]
            )
            lstm_cos_rmse = float(
                lstm_df.loc["target_wind_direction_cos_24h", "validation_rmse"]
            )
            rf_sin_rmse = float(
                rf_df.loc["target_wind_direction_sin_24h", "validation_rmse"]
            )
            rf_cos_rmse = float(
                rf_df.loc["target_wind_direction_cos_24h", "validation_rmse"]
            )
            wd_candidates = {
                "LSTM": compute_vector_rmse(lstm_sin_rmse, lstm_cos_rmse),
                "RF": compute_vector_rmse(rf_sin_rmse, rf_cos_rmse),
            }
            best_wd_family = min(wd_candidates.keys(), key=lambda k: wd_candidates[k])
            wd_files = (
                [
                    root_dir
                    / "multimetric_models"
                    / "weather_multimetric_lstm.keras",
                    root_dir
                    / "multimetric_models"
                    / "weather_lstm_preprocessing.pkl",
                ]
                if best_wd_family == "LSTM"
                else [
                    root_dir / "multimetric_models" / "wind_direction_sin_rf.pkl",
                    root_dir / "multimetric_models" / "wind_direction_cos_rf.pkl",
                ]
            )
            wd_art_checks = [
                verify_file_freshness(p, run_start_epoch) for p in wd_files
            ]
            if not all(ok for ok, _ in wd_art_checks):
                extracted["Wind direction"] = {
                    "fresh": False,
                    "error": "; ".join(m for ok, m in wd_art_checks if not ok),
                }
            else:
                wd_src_map = {
                    "LSTM": "multimetric_results/lstm_validation_metrics.csv (sqrt((sin_rmse^2+cos_rmse^2)/2))",
                    "RF": "multimetric_results/rf_metrics_comparison.csv (sqrt((sin_rmse^2+cos_rmse^2)/2))",
                }
                extracted["Wind direction"] = {
                    "fresh": True,
                    "candidate_family": best_wd_family,
                    "candidate_score": wd_candidates[best_wd_family],
                    "candidate_source": wd_src_map[best_wd_family],
                    "naive_baseline_score": weather_baselines["Wind direction"],
                    "naive_baseline_source": "compute_fresh_weather_naive_baselines(multi_metric_training_data.csv[80%:], sqrt((sin_rmse^2+cos_rmse^2)/2))",
                    "artifact_files": wd_files,
                    "all_candidates": wd_candidates,
                    "lstm_table_df": lstm_df,
                }

    # 3. Rain probability (F1-based policy)
    ok_rain, msg_rain = verify_file_freshness(rain_comp_path, run_start_epoch)
    if not ok_rain:
        extracted["Rain probability"] = {"fresh": False, "error": msg_rain}
    else:
        rain_data = json.loads(rain_comp_path.read_text(encoding="utf-8"))
        rain_art = (
            root_dir
            / "multimetric_models"
            / "rain_classifier_rf_monsoon_candidate.pkl"
        )
        if not rain_art.exists():
            rain_art = root_dir / "multimetric_models" / "rain_classifier_rf.pkl"
        ok_r_art, msg_r_art = verify_file_freshness(rain_art, run_start_epoch)
        if not ok_r_art:
            extracted["Rain probability"] = {"fresh": False, "error": msg_r_art}
        else:
            cand_f1 = float(rain_data["validation_metrics"]["f1"])
            naive_f1 = float(rain_data["naive_validation_metrics"]["f1"])
            extracted["Rain probability"] = {
                "fresh": True,
                "candidate_family": "Random Forest",
                "candidate_score": cand_f1,
                "candidate_source": "multimetric_results/rain_classifier_monsoon_candidate.json (validation_metrics.f1)",
                "naive_baseline_score": naive_f1,
                "naive_baseline_source": "multimetric_results/rain_classifier_monsoon_candidate.json (naive_validation_metrics.f1)",
                "artifact_files": [rain_art],
                "rain_data": rain_data,
            }

    return extracted


def _register_approved_candidate_version(
    metric: str,
    contract_cfg: dict[str, Any],
    cand_info: dict[str, Any],
    model_registry: Any,
    dataset_api: Any = None,
) -> int:
    """
    Package and register a strictly approved same-family candidate as a new version
    in Hopsworks Model Registry without deleting or overwriting existing versions.
    """
    reg_name = contract_cfg["registry_model"]
    framework = contract_cfg["framework"]
    target_col = contract_cfg["target_column"]

    with tempfile.TemporaryDirectory() as tmp_dir:
        stage_dir = Path(tmp_dir) / reg_name
        stage_dir.mkdir(parents=True, exist_ok=True)

        for src_path in cand_info["artifact_files"]:
            src = Path(src_path)
            dest_name = (
                "rain_classifier_rf.pkl"
                if reg_name == "rain_probability_rf"
                else src.name
            )
            shutil.copy2(src, stage_dir / dest_name)

        if metric == "AQI":
            metrics_payload = {
                "MAE": round(float(cand_info["candidate_mae"]), 6),
                "RMSE": round(float(cand_info["candidate_score"]), 6),
                "R2": round(float(cand_info["candidate_r2"]), 6),
            }
            metadata = {
                "model_name": reg_name,
                "target": target_col,
                "forecast_horizon_hours": 24,
                "features": AQI_LSTM_FEATURES,
                "validation_metrics": metrics_payload,
            }
            description = "LSTM AQI 24-hour forecasting model promoted by Phase 5 validation gate."
        elif metric in ("Temperature", "Humidity", "Precipitation", "UV", "Wind speed"):
            metrics_payload = {
                "MAE": round(float(cand_info["candidate_mae"]), 6),
                "RMSE": round(float(cand_info["candidate_score"]), 6),
            }
            metadata = {
                "model_name": reg_name,
                "target": target_col,
                "features": WEATHER_SARIMAX_FEATURES,
                "framework": "statsmodels SARIMAX",
                "selection": "best_validation_rmse_candidate",
                "forecast_horizon_hours": 24,
                "validation_metrics": metrics_payload,
                "description": f"SARIMAX 24-hour forecast for {target_col}. Promoted by Phase 5 validation gate.",
            }
            description = metadata["description"]
        elif metric == "Wind direction":
            lstm_df: pd.DataFrame = cand_info["lstm_table_df"]
            prep_path = [
                p for p in cand_info["artifact_files"] if "preprocessing" in Path(p).name
            ][0]
            prep = joblib.load(prep_path)
            target_map = {
                "temperature": "target_temperature_24h",
                "humidity": "target_humidity_24h",
                "precipitation": "target_precipitation_24h",
                "uv": "target_uv_24h",
                "wind_speed": "target_wind_speed_24h",
                "wind_direction_sin": "target_wind_direction_sin_24h",
                "wind_direction_cos": "target_wind_direction_cos_24h",
            }
            target_val_metrics = {}
            metrics_payload = {}
            for short_name, full_targ in target_map.items():
                row = lstm_df.loc[full_targ]
                m_entry = {
                    "MAE": round(float(row["validation_mae"]), 6),
                    "RMSE": round(float(row["validation_rmse"]), 6),
                    "R2": round(float(row["validation_r2"]), 6),
                }
                target_val_metrics[short_name] = m_entry
                for k, v in m_entry.items():
                    metrics_payload[f"{short_name}_{k}"] = v
            metadata = {
                "model_name": reg_name,
                "targets": prep["targets"],
                "features": prep["features"],
                "sequence_length": prep["sequence_length"],
                "framework": "TensorFlow Keras",
                "forecast_horizon_hours": 24,
                "target_validation_metrics": target_val_metrics,
                "validation_metrics": metrics_payload,
                "selection": "multi_target_comparison_candidate",
                "description": "Multi-target 24-hour weather LSTM promoted by Phase 5 validation gate.",
            }
            description = metadata["description"]
        elif metric == "Rain probability":
            rain_data = cand_info["rain_data"]
            val_m = rain_data["validation_metrics"]
            metrics_payload = {
                "F1": round(float(val_m["f1"]), 6),
                "PR_AUC": round(float(val_m["pr_auc"]), 6),
                "RMSE": round(float(val_m["rmse"]), 6),
                "MAE": round(float(val_m["mae"]), 6),
                "R2": round(float(val_m["r2"]), 6),
            }
            metadata = {
                "model_name": reg_name,
                "target": "rain_probability_24h",
                "features": rain_data["features"],
                "framework": "RandomForestClassifier",
                "probability_threshold": float(rain_data["threshold"]),
                "selection": "validation_selected_threshold",
                "forecast_horizon_hours": 24,
                "validation_metrics": metrics_payload,
                "description": "Random Forest rain probability classifier promoted by Phase 5 validation gate.",
            }
            description = metadata["description"]
        else:
            raise ValueError(f"Unsupported metric for registration: {metric}")

        with open(stage_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

        module = getattr(model_registry, framework)
        model_instance = module.create_model(
            name=reg_name,
            metrics=metrics_payload,
            description=description,
        )
        registered = model_instance.save(
            str(stage_dir),
            await_registration=480,
            keep_original_files=True,
        )
        if dataset_api is not None and hasattr(registered, "model_files_path"):
            if not dataset_api.path_exists(registered.model_files_path):
                raise RuntimeError(
                    f"Remote artifacts verification failed for {reg_name}: {registered.model_files_path}"
                )
        return int(getattr(registered, "version", 0))


def evaluate_all_promotions(
    root_dir: Path = PROJECT_ROOT,
    model_registry: Any = None,
    dataset_api: Any = None,
    run_start_epoch: float | None = None,
    apply_registry_writes: bool = False,
    multimetric_train_df: pd.DataFrame | None = None,
    output_report_path: Path | None = None,
) -> dict[str, Any]:
    """
    Evaluate all eight forecast metrics against their pinned Hopsworks Model Registry
    incumbent and 24-hour Naive Baseline using should_promote() from model_promotion.py.
    """
    contract = resolve_active_champion_contract(root_dir=root_dir)
    fresh_data = load_fresh_candidates_and_baselines(
        root_dir=root_dir,
        run_start_epoch=run_start_epoch,
        multimetric_train_df=multimetric_train_df,
    )

    if model_registry is None:
        try:
            from dotenv import load_dotenv
            import hopsworks

            load_dotenv(root_dir / ".env")
            project = hopsworks.login(engine="python")
            model_registry = project.get_model_registry()
            if dataset_api is None:
                dataset_api = project.get_dataset_api()
        except Exception:
            model_registry = None

    decisions: dict[str, dict[str, Any]] = {}
    any_registry_write = False

    for metric, cfg in contract.items():
        reg_model = cfg["registry_model"]
        reg_version = int(cfg["registry_version"])
        compatible_family = cfg["compatible_family"]
        eval_metric = cfg["evaluation_metric"]
        direction = cfg["direction"]
        cand_info = fresh_data.get(metric, {"fresh": False, "error": "Missing evaluation entry."})

        if not cand_info.get("fresh", False):
            decisions[metric] = {
                "metric": metric,
                "target_registry_model": reg_model,
                "active_pinned_version": reg_version,
                "compatible_family": compatible_family,
                "candidate_model_family": None,
                "evaluation_metric": eval_metric,
                "direction": direction,
                "candidate_validation_score": None,
                "incumbent_validation_score": None,
                "naive_baseline_validation_score": None,
                "should_promote": False,
                "decision": "REJECTED_STALE_OR_MISSING_ARTIFACTS",
                "reason": cand_info.get("error", "Stale or missing validation artifacts."),
                "would_write_to_registry": False,
                "registry_write_executed": False,
                "new_registered_version": None,
            }
            continue

        cand_family = str(cand_info["candidate_family"])
        cand_score = float(cand_info["candidate_score"])
        naive_score = float(cand_info["naive_baseline_score"])

        inc_score, inc_source = fetch_incumbent_validation_score(
            metric=metric,
            registry_model=reg_model,
            registry_version=reg_version,
            model_registry=model_registry,
            rain_candidate_data=cand_info.get("rain_data"),
        )

        if inc_score is None:
            promoted, reason = should_promote(
                candidate=cand_score,
                incumbent=None,
                baseline=naive_score,
                direction=direction,
            )
            decisions[metric] = {
                "metric": metric,
                "target_registry_model": reg_model,
                "active_pinned_version": reg_version,
                "compatible_family": compatible_family,
                "candidate_model_family": cand_family,
                "evaluation_metric": eval_metric,
                "direction": direction,
                "candidate_validation_score": round(cand_score, 6),
                "incumbent_validation_score": None,
                "incumbent_source": inc_source,
                "naive_baseline_validation_score": round(naive_score, 6),
                "should_promote": False,
                "decision": "RETAIN_CHAMPION_MISSING_INCUMBENT_METRICS",
                "reason": f"{reason} ({inc_source})",
                "would_write_to_registry": False,
                "registry_write_executed": False,
                "new_registered_version": None,
            }
            continue

        # Enforce epsilon improvement guard so floating-point roundoff on identical scores
        # does not trigger a spurious promotion
        effective_cand = cand_score
        if abs(cand_score - inc_score) <= IMPROVEMENT_EPSILON:
            effective_cand = inc_score

        promoted, reason = should_promote(
            candidate=effective_cand,
            incumbent=inc_score,
            baseline=naive_score,
            direction=direction,
        )

        family_compatible = cand_family == compatible_family
        would_write = bool(promoted and family_compatible)
        write_executed = False
        new_version: int | None = None

        if not promoted:
            if direction == "lower" and cand_score >= naive_score:
                decision_code = "RETAIN_BASELINE"
            elif (
                cfg["current_status"] == "RETAIN_BASELINE"
                and direction == "lower"
                and inc_score >= naive_score
            ):
                decision_code = "RETAIN_BASELINE"
            else:
                decision_code = "RETAIN_EXISTING_CHAMPION"
        elif not family_compatible:
            decision_code = "CROSS_FAMILY_WINNER_REQUIRES_FORECAST_AGENT_ADAPTER"
            reason = (
                f"{reason} However, candidate family '{cand_family}' differs from "
                f"ForecastAgent pinned family '{compatible_family}' ({reg_model}); "
                "automatic registry write skipped to avoid unmapped model creation."
            )
        else:
            decision_code = "PROMOTE_NEW_VERSION"
            if apply_registry_writes:
                new_version = _register_approved_candidate_version(
                    metric=metric,
                    contract_cfg=cfg,
                    cand_info=cand_info,
                    model_registry=model_registry,
                    dataset_api=dataset_api,
                )
                write_executed = True
                any_registry_write = True

        decisions[metric] = {
            "metric": metric,
            "target_registry_model": reg_model,
            "active_pinned_version": reg_version,
            "compatible_family": compatible_family,
            "candidate_model_family": cand_family,
            "evaluation_metric": eval_metric,
            "direction": direction,
            "candidate_validation_score": round(cand_score, 6),
            "candidate_source": cand_info.get("candidate_source", "current_training_run_validation_output"),
            "incumbent_validation_score": round(inc_score, 6),
            "incumbent_source": inc_source,
            "naive_baseline_validation_score": round(naive_score, 6),
            "naive_baseline_source": cand_info.get("naive_baseline_source", "current_training_run_validation_split"),
            "should_promote": bool(promoted),
            "decision": decision_code,
            "reason": reason,
            "would_write_to_registry": would_write,
            "registry_write_executed": write_executed,
            "new_registered_version": new_version,
            "activation_requires_phase4_pin_update": True,
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": (
            "apply_registry_writes"
            if apply_registry_writes
            else "decision_only_no_registry_writes"
        ),
        "run_start_epoch": run_start_epoch,
        "any_registry_write_executed": any_registry_write,
        "activation_limitation": (
            "Phase 4 ForecastAgent._load_registry_models() and generate_forecasts() "
            "use hardcoded (model_name, version) pins (e.g., temperature_sarimax v2, "
            "aqi_lstm v1) and fixed Naive baseline assignments for Precipitation, UV, "
            "and Wind speed. Because Phase 1-4 files are frozen, a newly registered "
            "Hopsworks Model Registry version (e.g., v3) cannot automatically become "
            "active at inference time without a manual version-pin update in "
            "phase4/forecast_agent.py and multimetric_results/promotion_review.json. "
            "Production Model Registry writes therefore remain disabled by default."
        ),
        "metrics": decisions,
    }

    if output_report_path is not None:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 5 validation-gated Hopsworks Model Registry promotion evaluator."
    )
    parser.add_argument(
        "--run-start-epoch",
        type=float,
        default=None,
        help="Minimum Unix epoch modification timestamp required for fresh training outputs.",
    )
    parser.add_argument(
        "--run-start-epoch-file",
        type=str,
        default=None,
        help="Path to file containing the run-start Unix epoch timestamp.",
    )
    parser.add_argument(
        "--apply-registry-writes",
        action="store_true",
        help="Execute Hopsworks Model Registry registration for strictly approved candidates.",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default=str(PROJECT_ROOT / "multimetric_results" / "phase5_promotion_report.json"),
        help="Output path for the separate Phase 5 promotion report JSON.",
    )
    args = parser.parse_args()

    run_start = args.run_start_epoch
    if run_start is None and args.run_start_epoch_file:
        epoch_file = Path(args.run_start_epoch_file)
        if not epoch_file.exists():
            raise FileNotFoundError(
                f"Run start epoch file not found: {epoch_file}"
            )
        run_start = float(epoch_file.read_text(encoding="utf-8").strip())

    report = evaluate_all_promotions(
        root_dir=PROJECT_ROOT,
        run_start_epoch=run_start,
        apply_registry_writes=bool(args.apply_registry_writes),
        output_report_path=Path(args.output_report),
    )

    print("=" * 88)
    print(f"PHASE 5 MODEL PROMOTION REPORT (mode={report['mode']})")
    print("=" * 88)
    for metric, entry in report["metrics"].items():
        print(
            f"- {metric:16s} | cand={entry['candidate_model_family']} ({entry['candidate_validation_score']}) "
            f"| inc={entry['target_registry_model']} v{entry['active_pinned_version']} ({entry['incumbent_validation_score']}) "
            f"| naive={entry['naive_baseline_validation_score']} "
            f"| promote={entry['should_promote']} | would_write={entry['would_write_to_registry']} "
            f"| decision={entry['decision']}"
        )
    print("=" * 88)


if __name__ == "__main__":
    main()
