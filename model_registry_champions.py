from math import isfinite
from typing import Any

from model_promotion import should_promote

APPROVAL_TAG = "agentweather_validation_approval_v1"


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


def resolve_registry_champion(registry, metric, config):
    """Choose the newest compatible version whose recorded validation gate passed."""
    name = config["registry_model"]
    initial_version = int(config["registry_version"])
    versions = sorted(registry.get_models(name), key=lambda model: int(model.version), reverse=True)
    for model in versions:
        if int(model.version) <= initial_version:
            break
        approval = model.get_tags().get(APPROVAL_TAG)
        if not isinstance(approval, dict):
            continue
        if (
            approval.get("metric") != metric
            or approval.get("model_name") != name
            or approval.get("version") != int(model.version)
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
        if qualifies:
            return int(model.version), approval
    return initial_version, None
