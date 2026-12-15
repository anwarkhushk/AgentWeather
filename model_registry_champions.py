import hashlib
import json
from math import isfinite
from pathlib import Path
from typing import Any

from model_promotion import should_promote

APPROVAL_FILENAME = "agentweather_validation_approval.json"
APPROVED_DESCRIPTION_PREFIX = "AgentWeather validation-gated candidate."


# Initial serving models and their compatible candidate families.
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


def artifact_digests(directory):
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.iterdir()
        if path.is_file() and path.name != APPROVAL_FILENAME and not path.name.startswith(".")
    }


def resolve_registry_champion(registry, metric, config):
    """Serve a registry version only after verifying its gate evidence and artifact contents."""
    name = config["registry_model"]
    initial_version = int(config["registry_version"])
    versions = sorted(registry.get_models(name), key=lambda model: int(model.version), reverse=True)
    for model in versions:
        version = int(model.version)
        if version <= initial_version:
            break
        if not str(model.description or "").startswith(APPROVED_DESCRIPTION_PREFIX):
            continue

        directory = Path(model.download())
        manifest = directory / APPROVAL_FILENAME
        if not manifest.is_file():
            continue
        try:
            approval = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(approval, dict):
            continue
        previous_version = approval.get("incumbent_version")
        if (
            approval.get("metric") != metric
            or approval.get("model_name") != name
            or not isinstance(previous_version, int)
            or not initial_version <= previous_version < version
            or approval.get("evaluation_metric") != config["evaluation_metric"]
            or approval.get("direction") != config["direction"]
            or not isinstance(approval.get("validation_rmse"), (int, float))
            or not isfinite(approval["validation_rmse"])
            or approval["validation_rmse"] <= 0
        ):
            continue
        qualifies, _ = should_promote(
            approval.get("candidate"), approval.get("incumbent"),
            approval.get("baseline"), direction=config["direction"],
        )
        digests = approval.get("artifact_sha256")
        if qualifies and digests and digests == artifact_digests(directory):
            return version, {**approval, "version": version}
    return initial_version, None
