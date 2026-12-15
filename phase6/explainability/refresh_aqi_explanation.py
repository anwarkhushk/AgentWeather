"""Refresh AQI explanations from an approved registry model and a recorded live input."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import hopsworks
import joblib
import pandas as pd
from dotenv import load_dotenv

from run_explainability import (
    LSTM_SEQUENCE_LENGTH,
    OUT_DIR,
    PROJECT_ROOT,
    explain_aqi_lstm,
    transform_live_features_in_memory,
)
from forecast_ledger_state import STATE_FEATURE_GROUP, latest_checkpoint
from model_registry_champions import (
    ACTIVE_CHAMPION_CONTRACT,
    artifact_digests,
    resolve_registry_champion,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Completed remote forecast to explain")
    parser.add_argument("--output", type=Path, default=OUT_DIR / "aqi_registry_explanation.json")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    project = hopsworks.login(engine="python")
    registry = project.get_model_registry()
    version, approval = resolve_registry_champion(
        registry, "AQI", ACTIVE_CHAMPION_CONTRACT["AQI"]
    )
    if not approval:
        raise ValueError("There is no validation-approved AQI registry artifact.")
    directory = Path(registry.get_model("aqi_lstm", version).download())
    if approval["artifact_sha256"] != artifact_digests(directory):
        raise ValueError("AQI model files differ from the approved hashes.")

    group = project.get_feature_store().get_feature_group(*STATE_FEATURE_GROUP)
    records = group.read()
    completed = records.loc[records["completed"].eq(True)]
    checkpoint = latest_checkpoint(completed, run_id=args.run_id, include_inputs=True)
    if not checkpoint or checkpoint.get("errors"):
        raise ValueError("A completed forecast checkpoint is required.")
    recorded = checkpoint["forecasts"]["AQI"]
    if recorded["model_name"] != "aqi_lstm" or int(recorded["model_version"]) != version:
        raise ValueError("The requested forecast used a different AQI model version.")

    # Weather preprocessing supplies the same imputation medians used by the forecast.
    weather_entry = checkpoint["forecasts"]["Wind direction"]
    weather = registry.get_model("weather_multimetric_lstm", int(weather_entry["model_version"]))
    weather_dir = Path(weather.download())
    prep = joblib.load(weather_dir / "weather_lstm_preprocessing.pkl")
    frame = transform_live_features_in_memory(
        checkpoint["live_features_df"],
        reference_medians=dict(prep.get("feature_medians", {})),
    )
    origin = pd.Timestamp(recorded["feature_timestamp"])
    sequence = (
        frame.loc[frame["timestamp"] <= origin]
        .drop_duplicates(subset="timestamp", keep="last")
        .sort_values("timestamp")
        .tail(LSTM_SEQUENCE_LENGTH)
    )
    expected_hours = pd.date_range(end=origin, periods=LSTM_SEQUENCE_LENGTH, freq="h")
    if not pd.DatetimeIndex(sequence["timestamp"]).equals(expected_hours):
        raise ValueError("The checkpoint does not contain the exact hourly forecast window.")

    result = explain_aqi_lstm(
        model_path=directory / "lstm_aqi_final.keras",
        x_scaler_path=directory / "lstm_feature_scaler.pkl",
        y_scaler_path=directory / "lstm_target_scaler.pkl",
        registry_dir=directory,
        selection_entry={"model": "LSTM", "validation_RMSE": approval["validation_rmse"]},
        promotion_entry={
            "registry_model": "aqi_lstm",
            "registry_version": version,
            "status": "VALIDATION_PROMOTED",
        },
        train_df=pd.read_csv(PROJECT_ROOT / "training_data.csv"),
        test_df=pd.read_csv(PROJECT_ROOT / "testing_data.csv"),
        live_seq_df=sequence,
        latest_ts_str=origin.isoformat(),
        compare_phase3_predictions=False,
    )
    local = result["local_explanations"][0]
    prediction_error = abs(local["prediction_aqi"] - recorded["forecast_value"])
    if prediction_error > 1e-3:
        raise ValueError(f"Explained prediction differs from the live forecast by {prediction_error:.6g} AQI.")
    local["label"] = "Recorded production forecast"
    result.update(
        source_run_id=args.run_id,
        source_target_timestamp=recorded["target_timestamp"],
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        holdout_source="Checked-in chronological AQI split (training_data.csv and testing_data.csv)",
        verified_registry_sha256=approval["artifact_sha256"],
    )
    result["verification"].update(
        recorded_production_forecast_aqi=recorded["forecast_value"],
        production_forecast_abs_difference_aqi=prediction_error,
    )
    # This entry is only meaningful for a separate local artifact and a registry copy.
    result.pop("registry_parity_md5_match")
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Wrote {args.output} for aqi_lstm v{version} (production difference {prediction_error:.6g} AQI).")


if __name__ == "__main__":
    main()
