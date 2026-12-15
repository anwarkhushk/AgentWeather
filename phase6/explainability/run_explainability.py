#!/usr/bin/env python3
"""
AgentWeather Phase 6 — Model Explainability Pipeline (Read-Only on Phase 1–5)

Generates global, local, and temporal-lag explanations, numerical verification
checks, dashboard-ready JSON/CSV tables, and high-resolution plots exclusively
under `phase6/explainability/`.

Strict guarantees:
- Reads existing Phase 1–5 artifacts and datasets strictly in read-only mode.
- Does not retrain models, modify artifacts/preprocessing, install packages,
  or write to Hopsworks Feature Store / Model Registry.
- Reconciles selected models directly against `multimetric_results/final_model_selection.json`
  and `multimetric_results/promotion_review.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import site
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Silence noisy TensorFlow C++ logs and keep Matplotlib config writable
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/agentweather_mplconfig")

# Resolve project root portably from phase6/explainability/run_explainability.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = OUT_DIR / "plots"
TABLES_DIR = OUT_DIR / "tables"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Read-only fallback so matplotlib from user site-packages works inside venv
try:
    import matplotlib
except ModuleNotFoundError:
    user_site = site.getusersitepackages()
    if user_site and Path(user_site).exists() and user_site not in sys.path:
        sys.path.append(user_site)
    import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from phase4.config import (
    AQI_LSTM_FEATURES,
    LSTM_SEQUENCE_LENGTH,
    MULTIMETRIC_19_FEATURES,
    WEATHER_SARIMAX_FEATURES,
)
from phase4.feature_adapter import (
    degrees_to_compass,
    transform_live_features_in_memory,
)

# Deterministic seeds
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Styling
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
    }
)

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#C0392B",
    "slate": "#4A5568",
    "green": "#2E7D32",
    "purple": "#6B46C1",
    "light_gray": "#E2E8F0",
}

FEATURE_LABELS = {
    "us_aqi": "US AQI",
    "pm2_5": "PM2.5 (µg/m³)",
    "pm10": "PM10 (µg/m³)",
    "temperature_2m": "Temperature (°C)",
    "relative_humidity_2m": "Relative Humidity (%)",
    "pressure_msl": "Pressure MSL (hPa)",
    "wind_speed_10m": "Wind Speed (km/h hist.)",
    "wind_direction_10m": "Wind Direction (°)",
    "precipitation": "Precipitation (mm)",
    "uv_index": "UV Index",
    "wind_direction_sin": "Wind Dir sin(θ)",
    "wind_direction_cos": "Wind Dir cos(θ)",
    "hour": "Hour of Day",
    "day_of_week": "Day of Week",
    "month": "Month",
    "hour_sin": "Hour sin",
    "hour_cos": "Hour cos",
    "month_sin": "Month sin",
    "month_cos": "Month cos",
    "aqi_lag_24": "AQI Lag 24h",
    "aqi_rolling_mean_24h": "AQI 24h Rolling Mean",
}


def pretty_feature(name: str) -> str:
    return FEATURE_LABELS.get(name, name)


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]


def assert_all_finite(obj: Any, path: str = "root") -> None:
    """Recursively verify every float/int/array in output JSON is finite."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {path}: {obj}")
    elif isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.number) and not np.all(np.isfinite(obj)):
            raise ValueError(f"Non-finite value in ndarray at {path}")


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate exact deterministic calendar feature engineering from Phase 3."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    out["timestamp"] = ts
    out["hour"] = ts.dt.hour.astype(float)
    out["day_of_week"] = ts.dt.dayofweek.astype(float)
    out["month"] = ts.dt.month.astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    return out


def create_sequences(X_scaled: np.ndarray, seq_len: int) -> np.ndarray:
    """Create sliding 3D sequences (N - seq_len + 1, seq_len, F)."""
    n = len(X_scaled)
    if n < seq_len:
        raise ValueError(f"Need at least {seq_len} rows, got {n}")
    return np.stack(
        [X_scaled[i - seq_len + 1 : i + 1] for i in range(seq_len - 1, n)],
        axis=0,
    )


def circular_error_deg(actual_deg: np.ndarray, pred_deg: np.ndarray) -> np.ndarray:
    return np.abs((actual_deg - pred_deg + 180.0) % 360.0 - 180.0)


def integrated_gradients_lstm(
    model: tf.keras.Model,
    X_seq: np.ndarray,
    output_index: int = 0,
    baseline: np.ndarray | None = None,
    steps: int = 50,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute TensorFlow Integrated Gradients (Aumann-Shapley path integral)
    using the composite trapezoidal rule from baseline x0 to input x.

    Returns:
        ig_scaled: shape (N, T, F) attributions in model output (scaled) space
        f_x_scaled: shape (N,) model output at X_seq
        f_base_scaled: shape (N,) model output at baseline
    """
    X_arr = np.asarray(X_seq, dtype=np.float32)
    n_samples, seq_len, n_features = X_arr.shape
    if baseline is None:
        base_arr = np.zeros((1, seq_len, n_features), dtype=np.float32)
    else:
        base_arr = np.asarray(baseline, dtype=np.float32)
        if base_arr.ndim == 2:
            base_arr = base_arr[None, :, :]

    # Trapezoidal weights across steps+1 points alpha in [0, 1]
    alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    weights = np.ones(steps + 1, dtype=np.float32)
    weights[0] = 0.5
    weights[-1] = 0.5
    weights = weights / float(steps)

    @tf.function
    def grad_batch(x_batch: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            tape.watch(x_batch)
            preds = model(x_batch, training=False)
            target_out = preds[:, output_index]
        return tape.gradient(target_out, x_batch)

    ig_out = np.zeros_like(X_arr, dtype=np.float64)
    f_x_list = []

    base_tf = tf.constant(base_arr, dtype=tf.float32)
    f_base_val = float(model(base_tf, training=False).numpy()[0, output_index])
    f_base_arr = np.full(n_samples, f_base_val, dtype=np.float64)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xb = X_arr[start:end]
        diff = xb - base_arr  # (B, T, F)
        avg_grads = np.zeros_like(xb, dtype=np.float64)

        for alpha, w in zip(alphas, weights):
            interp = tf.constant(base_arr + alpha * diff, dtype=tf.float32)
            grads = grad_batch(interp).numpy().astype(np.float64)
            avg_grads += float(w) * grads

        ig_out[start:end] = diff.astype(np.float64) * avg_grads
        preds_b = model(tf.constant(xb, dtype=tf.float32), training=False).numpy()
        f_x_list.append(preds_b[:, output_index].astype(np.float64))

    f_x_arr = np.concatenate(f_x_list, axis=0)
    return ig_out, f_x_arr, f_base_arr


def saabas_rf_tree_path_contributions(
    rf_model: Any,
    X_df: pd.DataFrame,
    class_index: int = 1,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Compute exact Saabas tree-path feature attributions for a scikit-learn
    RandomForestClassifier (positive class probability).

    IMPORTANT: This is Saabas single-path tree attribution — NOT exact TreeSHAP.
    It satisfies exact additive completeness per instance:
        bias + sum_j(contrib[i, j]) == rf_model.predict_proba(X)[i, class_index]
    """
    X_arr = np.asarray(X_df, dtype=np.float32)
    n_samples, n_features = X_arr.shape
    n_trees = len(rf_model.estimators_)

    total_bias = 0.0
    total_contribs = np.zeros((n_samples, n_features), dtype=np.float64)
    total_preds = np.zeros(n_samples, dtype=np.float64)

    for est in rf_model.estimators_:
        tree = est.tree_
        # In sklearn >=1.4 RandomForestClassifier trees store normalized class
        # proportions in tree.value[:, 0, :]; normalize safely just in case.
        vals = tree.value[:, 0, :]
        denom = vals.sum(axis=1)
        probs = np.divide(
            vals[:, class_index],
            denom,
            out=np.zeros_like(denom, dtype=np.float64),
            where=denom > 0,
        )

        root_prob = float(probs[0])
        total_bias += root_prob

        node_indicator = tree.decision_path(X_arr)
        indptr = node_indicator.indptr
        indices = node_indicator.indices
        features = tree.feature

        for i in range(n_samples):
            path_nodes = indices[indptr[i] : indptr[i + 1]]
            total_preds[i] += probs[path_nodes[-1]]
            for step in range(len(path_nodes) - 1):
                parent = path_nodes[step]
                child = path_nodes[step + 1]
                feat_idx = features[parent]
                if feat_idx >= 0:
                    total_contribs[i, feat_idx] += probs[child] - probs[parent]

    bias = total_bias / n_trees
    contribs = total_contribs / n_trees
    preds = total_preds / n_trees
    return bias, contribs, preds


# ---------------------------------------------------------------------------
# Metric-specific explainability engines
# ---------------------------------------------------------------------------


def explain_sarimax_metric(
    metric_name: str,
    unit: str,
    artifact_path: Path,
    registry_path: Path,
    selection_entry: dict[str, Any],
    promotion_entry: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    latest_row_df: pd.DataFrame,
    latest_ts_str: str,
    clip_bounds: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Exact closed-form linear contribution analysis + permutation importance for SARIMAX(0,0,0)."""
    art = joblib.load(artifact_path)
    model = art["model"]
    x_scaler = art["x_scaler"]
    y_scaler = art["y_scaler"]
    features: list[str] = list(art["features"])
    target_col: str = str(art["target"])

    order = tuple(model.model.order)
    seasonal_order = tuple(model.model.seasonal_order)
    if order != (0, 0, 0) or seasonal_order != (0, 0, 0, 0):
        raise RuntimeError(
            f"{metric_name} SARIMAX is not order=(0,0,0): order={order}, seasonal={seasonal_order}"
        )

    # Extract exact parameters in standardized space & map to physical units
    params = np.asarray(model.params, dtype=np.float64)
    pvalues = np.asarray(model.pvalues, dtype=np.float64)
    bse = np.asarray(model.bse, dtype=np.float64)
    beta0_scaled = float(params[0])
    betas_scaled = params[1 : 1 + len(features)]
    betas_se_scaled = bse[1 : 1 + len(features)]
    betas_pvals = pvalues[1 : 1 + len(features)]

    y_mean = float(y_scaler.mean_[0])
    y_scale = float(y_scaler.scale_[0])

    baseline_physical = y_mean + y_scale * beta0_scaled
    betas_physical_per_sd = y_scale * betas_scaled
    betas_physical_per_raw_unit = betas_physical_per_sd / x_scaler.scale_

    # Verify exact mathematical equivalence against statsmodels get_forecast on test set
    X_test_df = test_df[features].copy()
    X_test_scaled = x_scaler.transform(X_test_df)
    y_test = test_df[target_col].to_numpy(dtype=np.float64)

    fc_verify_n = 200
    fc_scaled = np.asarray(
        model.get_forecast(steps=fc_verify_n, exog=X_test_scaled[:fc_verify_n]).predicted_mean,
        dtype=np.float64,
    )
    fc_phys = y_scaler.inverse_transform(fc_scaled.reshape(-1, 1)).ravel()
    lin_phys_all = baseline_physical + X_test_scaled @ betas_physical_per_sd
    max_linear_equiv_err = float(np.max(np.abs(fc_phys - lin_phys_all[:fc_verify_n])))

    # Exact local contributions across ALL test rows: phi_j(x) = (y_scale * beta_j) * z_j
    contribs_test = X_test_scaled * betas_physical_per_sd[None, :]
    completeness_err_test = float(
        np.max(np.abs((baseline_physical + contribs_test.sum(axis=1)) - lin_phys_all))
    )

    if clip_bounds is not None:
        pred_eval = np.clip(lin_phys_all, clip_bounds[0], clip_bounds[1])
        clipped_count = int(np.sum((lin_phys_all < clip_bounds[0]) | (lin_phys_all > clip_bounds[1])))
    else:
        pred_eval = lin_phys_all
        clipped_count = 0

    test_rmse = float(np.sqrt(mean_squared_error(y_test, pred_eval)))
    test_mae = float(mean_absolute_error(y_test, pred_eval))
    test_r2 = float(r2_score(y_test, pred_eval))

    # Test-set permutation importance (10 repeats, deterministic)
    rng = np.random.default_rng(RANDOM_SEED)
    n_repeats = 10
    perm_rmse_deltas = np.zeros((len(features), n_repeats), dtype=np.float64)
    perm_mae_deltas = np.zeros((len(features), n_repeats), dtype=np.float64)

    for j in range(len(features)):
        for r in range(n_repeats):
            X_perm = X_test_scaled.copy()
            X_perm[:, j] = X_perm[rng.permutation(len(X_test_scaled)), j]
            p_raw = baseline_physical + X_perm @ betas_physical_per_sd
            if clip_bounds is not None:
                p_raw = np.clip(p_raw, clip_bounds[0], clip_bounds[1])
            perm_rmse_deltas[j, r] = float(np.sqrt(mean_squared_error(y_test, p_raw))) - test_rmse
            perm_mae_deltas[j, r] = float(mean_absolute_error(y_test, p_raw)) - test_mae

    # Training-set mean check (baseline = E_train[y_hat] since E_train[z]=0)
    X_train_scaled = x_scaler.transform(train_df[features])
    train_mean_pred = float(np.mean(baseline_physical + X_train_scaled @ betas_physical_per_sd))

    global_rows = []
    for j, feat in enumerate(features):
        global_rows.append(
            {
                "feature": feat,
                "label": pretty_feature(feat),
                "mean_abs_linear_contribution": float(np.mean(np.abs(contribs_test[:, j]))),
                "mean_signed_contribution_test": float(np.mean(contribs_test[:, j])),
                "std_contribution_test": float(np.std(contribs_test[:, j])),
                "effect_per_1sd_physical": float(betas_physical_per_sd[j]),
                "effect_per_raw_unit_physical": float(betas_physical_per_raw_unit[j]),
                "beta_standardized": float(betas_scaled[j]),
                "beta_se_standardized": float(betas_se_scaled[j]),
                "pvalue": float(betas_pvals[j]),
                "perm_delta_rmse_mean": float(np.mean(perm_rmse_deltas[j])),
                "perm_delta_rmse_std": float(np.std(perm_rmse_deltas[j])),
                "perm_delta_mae_mean": float(np.mean(perm_mae_deltas[j])),
                "perm_delta_mae_std": float(np.std(perm_mae_deltas[j])),
            }
        )
    global_rows.sort(key=lambda d: d["mean_abs_linear_contribution"], reverse=True)

    # Local explanations: (1) latest Phase 4 live forecast, (2) peak high test event, (3) lowest test event
    def build_local_case(case_id: str, label: str, row_df: pd.DataFrame, ts_str: str, actual: float | None) -> dict[str, Any]:
        z = x_scaler.transform(row_df[features])[0]
        c = z * betas_physical_per_sd
        raw_pred = float(baseline_physical + np.sum(c))
        final_pred = float(np.clip(raw_pred, clip_bounds[0], clip_bounds[1])) if clip_bounds else raw_pred
        fc_one = float(
            y_scaler.inverse_transform(
                np.asarray(model.get_forecast(steps=1, exog=z.reshape(1, -1)).predicted_mean).reshape(-1, 1)
            ).ravel()[0]
        )
        comp_err = abs(raw_pred - fc_one)
        items = [
            {
                "feature": feat,
                "label": pretty_feature(feat),
                "raw_value": float(row_df[feat].iloc[0]),
                "z_score": float(z[j]),
                "contribution": float(c[j]),
            }
            for j, feat in enumerate(features)
        ]
        items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return {
            "case_id": case_id,
            "label": label,
            "feature_timestamp": ts_str,
            "baseline_value": float(baseline_physical),
            "raw_linear_prediction": raw_pred,
            "prediction": final_pred,
            "clipped": bool(abs(final_pred - raw_pred) > 1e-12),
            "actual_target_24h": actual,
            "completeness_abs_error": float(comp_err),
            "unit": unit,
            "contributions": items,
        }

    peak_idx = int(np.argmax(pred_eval))
    low_idx = int(np.argmin(pred_eval))

    local_cases = [
        build_local_case(
            "latest_phase4_live",
            "Latest Phase 4 Live Forecast",
            latest_row_df,
            latest_ts_str,
            None,
        ),
        build_local_case(
            "test_peak_high",
            f"Test Set Peak {metric_name}",
            test_df.iloc[[peak_idx]],
            pd.to_datetime(test_df["timestamp"].iloc[peak_idx]).isoformat(),
            float(y_test[peak_idx]),
        ),
        build_local_case(
            "test_extreme_low",
            f"Test Set Lowest {metric_name}",
            test_df.iloc[[low_idx]],
            pd.to_datetime(test_df["timestamp"].iloc[low_idx]).isoformat(),
            float(y_test[low_idx]),
        ),
    ]

    return {
        "metric": metric_name,
        "unit": unit,
        "selected_model": selection_entry["model"],
        "registry_model": promotion_entry["registry_model"],
        "registry_version": promotion_entry["registry_version"],
        "selection_status": promotion_entry["status"],
        "artifact_path": str(artifact_path.relative_to(PROJECT_ROOT)),
        "artifact_md5": file_md5(artifact_path),
        "registry_parity_md5_match": file_md5(artifact_path) == file_md5(registry_path),
        "model_structure": {
            "class": type(model).__name__,
            "order": list(order),
            "seasonal_order": list(seasonal_order),
            "trend": "c",
            "n_features": len(features),
            "features": features,
            "clip_bounds": list(clip_bounds) if clip_bounds else None,
        },
        "explainability_method": (
            "Exact Closed-Form Linear Contribution Decomposition (mathematically verified "
            "equivalent to SARIMAX(0,0,0) get_forecast and interventional linear attribution "
            "against training-mean baseline) + Test-Set Permutation Importance (10 repeats)"
        ),
        "verification": {
            "max_abs_diff_get_forecast_vs_linear_formula": max_linear_equiv_err,
            "max_abs_completeness_error_test": completeness_err_test,
            "training_mean_prediction_check": train_mean_pred,
            "baseline_physical": float(baseline_physical),
            "test_rows_evaluated": int(len(y_test)),
            "test_predictions_clipped_count": clipped_count,
            "test_RMSE": test_rmse,
            "test_MAE": test_mae,
            "test_R2": test_r2,
            "validation_RMSE": float(selection_entry["validation_RMSE"]),
            "validation_MAE": float(selection_entry["validation_MAE"]),
            "validation_R2": float(selection_entry["validation_R2"]),
        },
        "global_importance": global_rows,
        "local_explanations": local_cases,
    }


def explain_rain_rf(
    artifact_path: Path,
    registry_path: Path,
    selection_entry: dict[str, Any],
    promotion_entry: dict[str, Any],
    rain_meta: dict[str, Any],
    test_df: pd.DataFrame,
    latest_row_df: pd.DataFrame,
    latest_ts_str: str,
) -> dict[str, Any]:
    """Explain confirmed selected Rain Probability RandomForestClassifier using Saabas tree-path + PR-AUC permutation."""
    # Reconcile selection first
    if selection_entry.get("model") != "Random Forest" or promotion_entry.get("status") != "EXISTING_CHAMPION":
        raise RuntimeError("Rain probability Random Forest is not confirmed selected; aborting RF explanation.")

    rf = joblib.load(artifact_path)
    features = list(rf.feature_names_in_)
    X_test = test_df[features].copy()
    y_test = test_df["target_rain_probability_24h"].astype(int).to_numpy()

    probs_test = rf.predict_proba(X_test)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, probs_test))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, probs_test)))
    test_mae = float(mean_absolute_error(y_test, probs_test))
    test_r2 = float(r2_score(y_test, probs_test))

    # Test-set permutation importance scored by PR-AUC and negative RMSE (5 repeats)
    perm_pr = permutation_importance(
        rf,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    # Also compute probability RMSE permutation manually (5 repeats, deterministic)
    rng = np.random.default_rng(RANDOM_SEED)
    n_repeats_rmse = 5
    perm_rmse_deltas = np.zeros((len(features), n_repeats_rmse), dtype=np.float64)
    X_test_np = X_test.to_numpy(copy=True)
    for j in range(len(features)):
        for r in range(n_repeats_rmse):
            Xp = X_test_np.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            p_perm = rf.predict_proba(pd.DataFrame(Xp, columns=features))[:, 1]
            perm_rmse_deltas[j, r] = float(np.sqrt(mean_squared_error(y_test, p_perm))) - test_rmse

    # Global Saabas tree-path attribution on deterministic 1,000-row representative subsample
    sample_idx = np.linspace(0, len(X_test) - 1, 1000, dtype=int)
    bias_global, contribs_sample, preds_saabas_sample = saabas_rf_tree_path_contributions(
        rf, X_test.iloc[sample_idx], class_index=1
    )
    saabas_pred_diff = float(np.max(np.abs(preds_saabas_sample - probs_test[sample_idx])))
    saabas_completeness_err = float(
        np.max(np.abs((bias_global + contribs_sample.sum(axis=1)) - probs_test[sample_idx]))
    )

    gini_imp = rf.feature_importances_
    global_rows = []
    for j, feat in enumerate(features):
        global_rows.append(
            {
                "feature": feat,
                "label": pretty_feature(feat),
                "perm_delta_pr_auc_mean": float(perm_pr.importances_mean[j]),
                "perm_delta_pr_auc_std": float(perm_pr.importances_std[j]),
                "perm_delta_rmse_mean": float(np.mean(perm_rmse_deltas[j])),
                "perm_delta_rmse_std": float(np.std(perm_rmse_deltas[j])),
                "mean_abs_saabas_tree_path": float(np.mean(np.abs(contribs_sample[:, j]))),
                "mean_signed_saabas_tree_path": float(np.mean(contribs_sample[:, j])),
                "gini_mdi_importance": float(gini_imp[j]),
            }
        )
    global_rows.sort(key=lambda d: d["perm_delta_pr_auc_mean"], reverse=True)

    # Local tree-path explanations:
    # 1. Latest Phase 4 live forecast
    # 2. Highest predicted rain probability true-positive monsoon event in test set
    # 3. Threshold-crossing (~0.15-0.25) true-positive rain event in test set
    pos_indices = np.where(y_test == 1)[0]
    peak_pos_idx = int(pos_indices[np.argmax(probs_test[pos_indices])])
    borderline_candidates = pos_indices[
        (probs_test[pos_indices] >= 0.15) & (probs_test[pos_indices] <= 0.30)
    ]
    if len(borderline_candidates) > 0:
        borderline_idx = int(
            borderline_candidates[np.argmin(np.abs(probs_test[borderline_candidates] - 0.20))]
        )
    else:
        borderline_idx = int(pos_indices[np.argmin(np.abs(probs_test[pos_indices] - 0.15))])

    def build_local_rf_case(case_id: str, label: str, row_df: pd.DataFrame, ts_str: str, actual: int | None) -> dict[str, Any]:
        bias, c_mat, _ = saabas_rf_tree_path_contributions(rf, row_df[features], class_index=1)
        c = c_mat[0]
        rf_prob = float(rf.predict_proba(row_df[features])[0, 1])
        comp_err = abs((bias + float(np.sum(c))) - rf_prob)
        items = [
            {
                "feature": feat,
                "label": pretty_feature(feat),
                "raw_value": float(row_df[feat].iloc[0]),
                "tree_path_contribution": float(c[j]),
            }
            for j, feat in enumerate(features)
        ]
        items.sort(key=lambda d: abs(d["tree_path_contribution"]), reverse=True)
        return {
            "case_id": case_id,
            "label": label,
            "feature_timestamp": ts_str,
            "tree_path_root_baseline_prob": float(bias),
            "predicted_probability": rf_prob,
            "predicted_percentage": round(rf_prob * 100.0, 2),
            "crosses_monsoon_threshold_0_15": bool(rf_prob >= 0.15),
            "crosses_incumbent_threshold_0_05": bool(rf_prob >= 0.05),
            "actual_rain_24h": actual,
            "completeness_abs_error": float(comp_err),
            "attribution_method_label": "Saabas tree-path attribution (NOT exact TreeSHAP)",
            "contributions": items,
        }

    local_cases = [
        build_local_rf_case(
            "latest_phase4_live",
            "Latest Phase 4 Live Forecast (Dry Regime)",
            latest_row_df,
            latest_ts_str,
            None,
        ),
        build_local_rf_case(
            "test_peak_monsoon_rain",
            "Test Set Highest-Probability Monsoon Rain Event",
            test_df.iloc[[peak_pos_idx]],
            pd.to_datetime(test_df["timestamp"].iloc[peak_pos_idx]).isoformat(),
            int(y_test[peak_pos_idx]),
        ),
        build_local_rf_case(
            "test_threshold_crossing_rain",
            "Test Set Threshold-Crossing Rain Event (~0.20 prob)",
            test_df.iloc[[borderline_idx]],
            pd.to_datetime(test_df["timestamp"].iloc[borderline_idx]).isoformat(),
            int(y_test[borderline_idx]),
        ),
    ]

    return {
        "metric": "Rain probability",
        "unit": "probability [0, 1]",
        "selected_model": selection_entry["model"],
        "registry_model": promotion_entry["registry_model"],
        "registry_version": promotion_entry["registry_version"],
        "selection_status": promotion_entry["status"],
        "selection_reconciliation": {
            "confirmed_selected_for_probability": True,
            "reason": (
                "Confirmed selected in final_model_selection.json (model='Random Forest'), "
                "promotion_review.json (status='EXISTING_CHAMPION', registry_model='rain_probability_rf' v1), "
                "and actively executed in phase4/forecast_agent.py. Beats Naive baseline on validation "
                "PR-AUC (0.2083 vs 0.1304) and probability RMSE (0.2148 vs 0.2718). promotion_candidate=false "
                "solely reflects that monsoon-threshold candidate (0.15) shares identical weights with v1 and "
                "its binary F1 (0.3002) does not exceed Naive 24h binary persistence F1 (0.3057), so no v2 replacement was promoted."
            ),
            "monsoon_validated_threshold": float(selection_entry.get("threshold", 0.15)),
            "registered_incumbent_threshold": 0.05,
            "validation_F1_at_0_15": float(selection_entry["validation_F1"]),
            "validation_F1_at_0_05": float(selection_entry["incumbent_threshold_0.05_F1"]),
            "naive_validation_F1": float(selection_entry["naive_validation_F1"]),
            "validation_PR_AUC": float(selection_entry["validation_PR_AUC"]),
            "naive_validation_PR_AUC": float(selection_entry["naive_validation_PR_AUC"]),
            "validation_RMSE": float(selection_entry["validation_RMSE"]),
            "naive_validation_RMSE": float(selection_entry["naive_validation_RMSE"]),
        },
        "artifact_path": str(artifact_path.relative_to(PROJECT_ROOT)),
        "artifact_md5": file_md5(artifact_path),
        "registry_parity_md5_match": file_md5(artifact_path) == file_md5(registry_path),
        "model_structure": {
            "class": type(rf).__name__,
            "n_estimators": int(rf.n_estimators),
            "max_depth": int(rf.max_depth),
            "class_weight": str(rf.class_weight),
            "n_features": len(features),
            "features": features,
        },
        "explainability_method": (
            "Saabas Tree-Path Attribution (NOT exact TreeSHAP; exact additive decision-path "
            "decomposition across all 150 trees) + Test-Set Permutation Importance (PR-AUC & "
            "probability RMSE, 5 repeats) + Gini MDI comparison"
        ),
        "method_caveat": (
            "Saabas tree-path attribution tracks conditional expectation shifts along each single "
            "root-to-leaf path rather than averaging over all feature coalitions (as TreeSHAP does). "
            "It satisfies exact per-prediction additivity (bias + sum = predict_proba) but is not "
            "coalition-consistent like TreeSHAP; shap is not installed in the workspace environment."
        ),
        "verification": {
            "saabas_global_subsample_rows": int(len(sample_idx)),
            "saabas_root_baseline_prob": float(bias_global),
            "saabas_max_abs_pred_diff": saabas_pred_diff,
            "saabas_max_abs_completeness_error": saabas_completeness_err,
            "test_rows_evaluated": int(len(y_test)),
            "test_positive_rain_rows": int(np.sum(y_test)),
            "test_positive_rate_pct": round(float(np.mean(y_test) * 100.0), 4),
            "test_PR_AUC": test_pr_auc,
            "test_RMSE": test_rmse,
            "test_MAE": test_mae,
            "test_R2": test_r2,
            "matches_monsoon_candidate_test_PR_AUC": abs(
                test_pr_auc - float(rain_meta["test_metrics"]["pr_auc"])
            ) < 1e-9,
        },
        "global_importance": global_rows,
        "local_explanations": local_cases,
    }


def explain_aqi_lstm(
    model_path: Path,
    x_scaler_path: Path,
    y_scaler_path: Path,
    registry_dir: Path,
    selection_entry: dict[str, Any],
    promotion_entry: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    live_seq_df: pd.DataFrame,
    latest_ts_str: str,
    *,
    compare_phase3_predictions: bool = True,
) -> dict[str, Any]:
    """Explain AQI LSTM via TensorFlow Integrated Gradients + grouped feature permutation importance."""
    model = tf.keras.models.load_model(model_path)
    x_scaler = joblib.load(x_scaler_path)
    y_scaler = joblib.load(y_scaler_path)
    features = list(AQI_LSTM_FEATURES)
    y_scale = float(y_scaler.scale_[0])

    X_train_scaled = x_scaler.transform(train_df[features].to_numpy())
    X_test_scaled = x_scaler.transform(test_df[features].to_numpy())
    y_test = test_df["target_aqi_24h"].to_numpy(dtype=np.float64)

    # Exact Phase 3 test sequence alignment: prepend final 23 training rows
    X_test_ctx = np.vstack([X_train_scaled[-(LSTM_SEQUENCE_LENGTH - 1) :], X_test_scaled])
    X_test_seq = create_sequences(X_test_ctx, LSTM_SEQUENCE_LENGTH)
    assert len(X_test_seq) == len(test_df), "AQI LSTM sequence alignment mismatch"

    preds_scaled_all = model.predict(X_test_seq, batch_size=256, verbose=0).ravel()
    preds_all = y_scaler.inverse_transform(preds_scaled_all.reshape(-1, 1)).ravel()
    test_rmse = float(np.sqrt(mean_squared_error(y_test, preds_all)))
    test_mae = float(mean_absolute_error(y_test, preds_all))
    test_r2 = float(r2_score(y_test, preds_all))

    # Parity check against saved lstm_test_predictions.csv
    saved_pred_diff = None
    saved_pred_csv = PROJECT_ROOT / "lstm_test_predictions.csv"
    if compare_phase3_predictions and saved_pred_csv.exists():
        saved_df = pd.read_csv(saved_pred_csv)
        if len(saved_df) == len(preds_all):
            saved_pred_diff = float(np.max(np.abs(saved_df["predicted"].to_numpy() - preds_all)))

    # 1. TensorFlow Integrated Gradients on 250 evenly spaced test sequences (m=50 steps)
    ig_n = 250
    ig_idx = np.linspace(0, len(X_test_seq) - 1, ig_n, dtype=int)
    ig_scaled, f_x_s, f_b_s = integrated_gradients_lstm(
        model, X_test_seq[ig_idx], output_index=0, steps=50, batch_size=64
    )
    ig_phys = ig_scaled * y_scale  # shape (250, 24, 8) in US AQI units
    f_x_phys = y_scaler.inverse_transform(f_x_s.reshape(-1, 1)).ravel()
    f_b_phys = y_scaler.inverse_transform(f_b_s.reshape(-1, 1)).ravel()

    comp_errors = np.abs((f_x_phys - f_b_phys) - ig_phys.sum(axis=(1, 2)))
    max_comp_err = float(np.max(comp_errors))
    mean_comp_err = float(np.mean(comp_errors))

    # Aggregate IG globally: per-feature signed sum over 24h window, and abs sum over 24h window
    ig_feat_net = ig_phys.sum(axis=1)  # (250, 8)
    ig_feat_abs = np.abs(ig_phys).sum(axis=1)  # (250, 8)
    # Temporal lag matrix: (24, 8) where lag 0 = t-23 (oldest), lag 23 = t-0 (most recent)
    ig_lag_feat_mean_abs = np.mean(np.abs(ig_phys), axis=0)  # (24, 8)
    ig_lag_total_mean_abs = np.sum(ig_lag_feat_mean_abs, axis=1)  # (24,)
    lag_total_sum = float(np.sum(ig_lag_total_mean_abs))

    # 2. Grouped Feature Permutation Importance (permute entire 24h trajectory of feature j across sequences)
    perm_n = 1500
    perm_idx = np.linspace(0, len(X_test_seq) - 1, perm_n, dtype=int)
    X_perm_base = X_test_seq[perm_idx]
    y_perm_base = y_test[perm_idx]
    base_pred_perm = preds_all[perm_idx]
    base_rmse_perm = float(np.sqrt(mean_squared_error(y_perm_base, base_pred_perm)))
    base_mae_perm = float(mean_absolute_error(y_perm_base, base_pred_perm))

    rng = np.random.default_rng(RANDOM_SEED)
    n_repeats = 5
    perm_rmse_deltas = np.zeros((len(features), n_repeats), dtype=np.float64)
    perm_mae_deltas = np.zeros((len(features), n_repeats), dtype=np.float64)

    for j in range(len(features)):
        for r in range(n_repeats):
            Xp = X_perm_base.copy()
            Xp[:, :, j] = Xp[rng.permutation(perm_n), :, j]
            p_s = model.predict(Xp, batch_size=256, verbose=0).ravel()
            p_phys = y_scaler.inverse_transform(p_s.reshape(-1, 1)).ravel()
            perm_rmse_deltas[j, r] = float(np.sqrt(mean_squared_error(y_perm_base, p_phys))) - base_rmse_perm
            perm_mae_deltas[j, r] = float(mean_absolute_error(y_perm_base, p_phys)) - base_mae_perm

    global_rows = []
    for j, feat in enumerate(features):
        global_rows.append(
            {
                "feature": feat,
                "label": pretty_feature(feat),
                "perm_delta_rmse_mean": float(np.mean(perm_rmse_deltas[j])),
                "perm_delta_rmse_std": float(np.std(perm_rmse_deltas[j])),
                "perm_delta_mae_mean": float(np.mean(perm_mae_deltas[j])),
                "perm_delta_mae_std": float(np.std(perm_mae_deltas[j])),
                "ig_mean_abs_net_24h_aqi": float(np.mean(np.abs(ig_feat_net[:, j]))),
                "ig_mean_abs_stepwise_24h_aqi": float(np.mean(ig_feat_abs[:, j])),
                "ig_mean_signed_24h_aqi": float(np.mean(ig_feat_net[:, j])),
            }
        )
    global_rows.sort(key=lambda d: d["perm_delta_rmse_mean"], reverse=True)

    # Temporal lag table (t-23 down to t-0)
    temporal_rows = []
    for pos in range(LSTM_SEQUENCE_LENGTH):
        hours_ago = LSTM_SEQUENCE_LENGTH - 1 - pos  # 23 down to 0
        row_d: dict[str, Any] = {
            "sequence_position": int(pos),
            "lag_label": f"t-{hours_ago}h",
            "hours_before_forecast_origin": int(hours_ago),
            "total_mean_abs_ig_aqi": float(ig_lag_total_mean_abs[pos]),
            "share_of_total_pct": float(ig_lag_total_mean_abs[pos] / lag_total_sum * 100.0)
            if lag_total_sum > 0
            else 0.0,
        }
        for j, feat in enumerate(features):
            row_d[feat] = float(ig_lag_feat_mean_abs[pos, j])
        temporal_rows.append(row_d)

    # Local Integrated Gradients explanations:
    # (1) Latest Phase 4 live forecast, (2) Peak AQI episode in test set, (3) Cleanest AQI episode in test set
    X_live_seq = x_scaler.transform(live_seq_df[features].to_numpy()).reshape(
        1, LSTM_SEQUENCE_LENGTH, len(features)
    )
    peak_idx = int(np.argmax(preds_all))
    low_idx = int(np.argmin(preds_all))

    local_inputs = np.concatenate(
        [X_live_seq, X_test_seq[[peak_idx]], X_test_seq[[low_idx]]], axis=0
    )
    ig_loc_s, fx_loc_s, fb_loc_s = integrated_gradients_lstm(
        model, local_inputs, output_index=0, steps=60, batch_size=3
    )
    ig_loc_phys = ig_loc_s * y_scale
    fx_loc_phys = y_scaler.inverse_transform(fx_loc_s.reshape(-1, 1)).ravel()
    fb_loc_phys = y_scaler.inverse_transform(fb_loc_s.reshape(-1, 1)).ravel()

    case_specs = [
        (
            "latest_phase4_live",
            "Latest Phase 4 Live Forecast",
            latest_ts_str,
            live_seq_df.iloc[-1],
            None,
        ),
        (
            "test_peak_aqi",
            "Test Set Peak Predicted AQI Episode",
            pd.to_datetime(test_df["timestamp"].iloc[peak_idx]).isoformat(),
            test_df.iloc[peak_idx],
            float(y_test[peak_idx]),
        ),
        (
            "test_low_aqi",
            "Test Set Cleanest Predicted AQI Episode",
            pd.to_datetime(test_df["timestamp"].iloc[low_idx]).isoformat(),
            test_df.iloc[low_idx],
            float(y_test[low_idx]),
        ),
    ]

    local_cases = []
    for idx_c, (cid, clabel, ts_str, latest_obs_row, actual_val) in enumerate(case_specs):
        net_by_feat = ig_loc_phys[idx_c].sum(axis=0)  # (8,)
        abs_by_feat = np.abs(ig_loc_phys[idx_c]).sum(axis=0)
        lag_net = ig_loc_phys[idx_c].sum(axis=1)  # (24,)
        comp_err = float(abs((fx_loc_phys[idx_c] - fb_loc_phys[idx_c]) - np.sum(net_by_feat)))
        pred_clipped = float(max(0.0, fx_loc_phys[idx_c]))
        items = [
            {
                "feature": feat,
                "label": pretty_feature(feat),
                "latest_hour_raw_value": float(latest_obs_row[feat]),
                "net_ig_contribution_24h": float(net_by_feat[j]),
                "abs_ig_magnitude_24h": float(abs_by_feat[j]),
            }
            for j, feat in enumerate(features)
        ]
        items.sort(key=lambda d: abs(d["net_ig_contribution_24h"]), reverse=True)
        local_cases.append(
            {
                "case_id": cid,
                "label": clabel,
                "feature_timestamp": ts_str,
                "baseline_prediction_aqi": float(fb_loc_phys[idx_c]),
                "raw_prediction_aqi": float(fx_loc_phys[idx_c]),
                "prediction_aqi": pred_clipped,
                "actual_target_24h": actual_val,
                "completeness_abs_error_aqi": comp_err,
                "contributions_by_feature": items,
                "net_contribution_by_lag_t23_to_t0": [float(v) for v in lag_net],
            }
        )

    return {
        "metric": "AQI",
        "unit": "US AQI",
        "selected_model": selection_entry["model"],
        "registry_model": promotion_entry["registry_model"],
        "registry_version": promotion_entry["registry_version"],
        "selection_status": promotion_entry["status"],
        "artifact_paths": [
            str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else path.name
            for path in (model_path, x_scaler_path, y_scaler_path)
        ],
        "artifact_md5": {
            "model": file_md5(model_path),
            "x_scaler": file_md5(x_scaler_path),
            "y_scaler": file_md5(y_scaler_path),
        },
        "registry_parity_md5_match": (
            file_md5(model_path) == file_md5(registry_dir / "lstm_aqi_final.keras")
            and file_md5(x_scaler_path) == file_md5(registry_dir / "lstm_feature_scaler.pkl")
            and file_md5(y_scaler_path) == file_md5(registry_dir / "lstm_target_scaler.pkl")
        ),
        "model_structure": {
            "framework": "TensorFlow Keras Sequential",
            "input_shape": [LSTM_SEQUENCE_LENGTH, len(features)],
            "output_shape": [1],
            "total_params": int(model.count_params()),
            "sequence_length": LSTM_SEQUENCE_LENGTH,
            "features": features,
        },
        "explainability_method": (
            "TensorFlow Integrated Gradients (trapezoidal path integral, m=50 global / m=60 local, "
            "training-mean zero baseline in standardized space) + Grouped Trajectory Permutation "
            "Importance (N=1,500 test sequences, 5 repeats)"
        ),
        "verification": {
            "test_sequences_evaluated": int(len(X_test_seq)),
            "test_RMSE": test_rmse,
            "test_MAE": test_mae,
            "test_R2": test_r2,
            "validation_RMSE": float(selection_entry["validation_RMSE"]),
            "validation_MAE": selection_entry.get("validation_MAE"),
            "validation_R2": selection_entry.get("validation_R2"),
            "max_abs_diff_vs_saved_lstm_test_predictions_csv": saved_pred_diff,
            "ig_global_sequences": ig_n,
            "ig_global_baseline_aqi": float(f_b_phys[0]),
            "ig_global_completeness_mean_abs_err_aqi": mean_comp_err,
            "ig_global_completeness_max_abs_err_aqi": max_comp_err,
            "perm_sequences_evaluated": perm_n,
            "perm_baseline_rmse": base_rmse_perm,
        },
        "global_importance": global_rows,
        "temporal_lag_attribution": temporal_rows,
        "temporal_lag_heatmap_24x8": ig_lag_feat_mean_abs.tolist(),
        "local_explanations": local_cases,
    }


def explain_wind_direction_lstm(
    model_path: Path,
    prep_path: Path,
    registry_dir: Path,
    selection_entry: dict[str, Any],
    promotion_entry: dict[str, Any],
    test_df: pd.DataFrame,
    live_seq_df: pd.DataFrame,
    latest_ts_str: str,
) -> dict[str, Any]:
    """Explain Wind Direction Multi-Target LSTM via Integrated Gradients (sin & cos) + Circular Angular Sensitivity."""
    model = tf.keras.models.load_model(model_path)
    prep = joblib.load(prep_path)
    x_scaler = prep["x_scaler"]
    y_scaler = prep["y_scaler"]
    features: list[str] = list(prep["features"])
    targets: list[str] = list(prep["targets"])
    seq_len = int(prep["sequence_length"])
    medians = prep["feature_medians"]

    sin_idx = targets.index("target_wind_direction_sin_24h")
    cos_idx = targets.index("target_wind_direction_cos_24h")
    sin_scale = float(y_scaler.scale_[sin_idx])
    cos_scale = float(y_scaler.scale_[cos_idx])

    X_test_clean = test_df[features].replace([np.inf, -np.inf], np.nan).fillna(medians).fillna(0)
    X_test_scaled = x_scaler.transform(X_test_clean)
    X_test_seq = create_sequences(X_test_scaled, seq_len)

    # Exact Phase 3 alignment: train_multimetric_lstm.py aligns targets from index seq_len - 1 onward
    aligned_test_df = test_df.iloc[seq_len - 1 :].reset_index(drop=True)
    actual_sin = aligned_test_df["target_wind_direction_sin_24h"].to_numpy(dtype=np.float64)
    actual_cos = aligned_test_df["target_wind_direction_cos_24h"].to_numpy(dtype=np.float64)
    actual_angle = np.degrees(np.arctan2(actual_sin, actual_cos)) % 360.0

    preds_scaled_all = model.predict(X_test_seq, batch_size=256, verbose=0)
    preds_all = y_scaler.inverse_transform(preds_scaled_all)
    pred_sin = preds_all[:, sin_idx]
    pred_cos = preds_all[:, cos_idx]
    pred_angle = np.degrees(np.arctan2(pred_sin, pred_cos)) % 360.0

    circ_err_all = circular_error_deg(actual_angle, pred_angle)
    test_circ_mae = float(np.mean(circ_err_all))
    test_vec_rmse = float(
        np.sqrt(0.5 * (mean_squared_error(actual_sin, pred_sin) + mean_squared_error(actual_cos, pred_cos)))
    )
    test_sin_rmse = float(np.sqrt(mean_squared_error(actual_sin, pred_sin)))
    test_cos_rmse = float(np.sqrt(mean_squared_error(actual_cos, pred_cos)))

    # 1. Integrated Gradients separately for sin (idx 5) and cos (idx 6) on 200 evenly spaced test sequences
    ig_n = 200
    ig_idx = np.linspace(0, len(X_test_seq) - 1, ig_n, dtype=int)

    ig_sin_s, fx_sin_s, fb_sin_s = integrated_gradients_lstm(
        model, X_test_seq[ig_idx], output_index=sin_idx, steps=50, batch_size=64
    )
    ig_cos_s, fx_cos_s, fb_cos_s = integrated_gradients_lstm(
        model, X_test_seq[ig_idx], output_index=cos_idx, steps=50, batch_size=64
    )

    ig_sin = ig_sin_s * sin_scale  # (200, 24, 19) in sin units
    ig_cos = ig_cos_s * cos_scale  # (200, 24, 19) in cos units

    fx_sin = float(y_scaler.mean_[sin_idx]) + sin_scale * fx_sin_s
    fb_sin = float(y_scaler.mean_[sin_idx]) + sin_scale * fb_sin_s
    fx_cos = float(y_scaler.mean_[cos_idx]) + cos_scale * fx_cos_s
    fb_cos = float(y_scaler.mean_[cos_idx]) + cos_scale * fb_cos_s

    comp_err_sin = np.abs((fx_sin - fb_sin) - ig_sin.sum(axis=(1, 2)))
    comp_err_cos = np.abs((fx_cos - fb_cos) - ig_cos.sum(axis=(1, 2)))

    ig_sin_net = ig_sin.sum(axis=1)  # (200, 19)
    ig_cos_net = ig_cos.sum(axis=1)  # (200, 19)
    ig_vec_net = np.sqrt(ig_sin_net**2 + ig_cos_net**2)  # combined 2D vector magnitude

    # Temporal lag attribution: vector magnitude per (lag, feature)
    ig_lag_feat_vec = np.mean(np.sqrt(ig_sin**2 + ig_cos**2), axis=0)  # (24, 19)
    ig_lag_feat_sin = np.mean(np.abs(ig_sin), axis=0)
    ig_lag_feat_cos = np.mean(np.abs(ig_cos), axis=0)
    ig_lag_total_vec = np.sum(ig_lag_feat_vec, axis=1)  # (24,)
    lag_sum_vec = float(np.sum(ig_lag_total_vec))

    # 2. Circular Angular Sensitivity (Grouped Feature Permutation across N=1,200 test sequences, 5 repeats)
    perm_n = 1200
    perm_idx = np.linspace(0, len(X_test_seq) - 1, perm_n, dtype=int)
    X_perm_base = X_test_seq[perm_idx]
    act_angle_sub = actual_angle[perm_idx]
    act_sin_sub = actual_sin[perm_idx]
    act_cos_sub = actual_cos[perm_idx]
    base_angle_sub = pred_angle[perm_idx]
    base_circ_mae_sub = float(np.mean(circular_error_deg(act_angle_sub, base_angle_sub)))
    base_vec_rmse_sub = float(
        np.sqrt(
            0.5
            * (
                mean_squared_error(act_sin_sub, pred_sin[perm_idx])
                + mean_squared_error(act_cos_sub, pred_cos[perm_idx])
            )
        )
    )

    rng = np.random.default_rng(RANDOM_SEED)
    n_repeats = 5
    perm_circ_mae_deltas = np.zeros((len(features), n_repeats), dtype=np.float64)
    perm_ang_shift_deg = np.zeros((len(features), n_repeats), dtype=np.float64)
    perm_vec_rmse_deltas = np.zeros((len(features), n_repeats), dtype=np.float64)

    for j in range(len(features)):
        for r in range(n_repeats):
            Xp = X_perm_base.copy()
            Xp[:, :, j] = Xp[rng.permutation(perm_n), :, j]
            p_s = model.predict(Xp, batch_size=256, verbose=0)
            p_inv = y_scaler.inverse_transform(p_s)
            ps, pc = p_inv[:, sin_idx], p_inv[:, cos_idx]
            pa = np.degrees(np.arctan2(ps, pc)) % 360.0
            perm_circ_mae_deltas[j, r] = float(np.mean(circular_error_deg(act_angle_sub, pa))) - base_circ_mae_sub
            perm_ang_shift_deg[j, r] = float(np.mean(circular_error_deg(base_angle_sub, pa)))
            v_rmse = float(
                np.sqrt(0.5 * (mean_squared_error(act_sin_sub, ps) + mean_squared_error(act_cos_sub, pc)))
            )
            perm_vec_rmse_deltas[j, r] = v_rmse - base_vec_rmse_sub

    global_rows = []
    for j, feat in enumerate(features):
        global_rows.append(
            {
                "feature": feat,
                "label": pretty_feature(feat),
                "mean_angular_shift_deg": float(np.mean(perm_ang_shift_deg[j])),
                "mean_angular_shift_deg_std": float(np.std(perm_ang_shift_deg[j])),
                "perm_delta_circular_mae_deg": float(np.mean(perm_circ_mae_deltas[j])),
                "perm_delta_circular_mae_deg_std": float(np.std(perm_circ_mae_deltas[j])),
                "perm_delta_vector_rmse": float(np.mean(perm_vec_rmse_deltas[j])),
                "ig_mean_vector_magnitude_24h": float(np.mean(ig_vec_net[:, j])),
                "ig_mean_abs_sin_24h": float(np.mean(np.abs(ig_sin_net[:, j]))),
                "ig_mean_abs_cos_24h": float(np.mean(np.abs(ig_cos_net[:, j]))),
            }
        )
    global_rows.sort(key=lambda d: d["mean_angular_shift_deg"], reverse=True)

    # Temporal lag table (t-23 down to t-0)
    temporal_rows = []
    for pos in range(seq_len):
        hours_ago = seq_len - 1 - pos
        row_d: dict[str, Any] = {
            "sequence_position": int(pos),
            "lag_label": f"t-{hours_ago}h",
            "hours_before_forecast_origin": int(hours_ago),
            "total_mean_vector_ig": float(ig_lag_total_vec[pos]),
            "total_mean_abs_sin_ig": float(np.sum(ig_lag_feat_sin[pos])),
            "total_mean_abs_cos_ig": float(np.sum(ig_lag_feat_cos[pos])),
            "share_of_total_pct": float(ig_lag_total_vec[pos] / lag_sum_vec * 100.0)
            if lag_sum_vec > 0
            else 0.0,
        }
        for j, feat in enumerate(features):
            row_d[feat] = float(ig_lag_feat_vec[pos, j])
        temporal_rows.append(row_d)

    # Local Integrated Gradients explanations:
    # (1) Latest Phase 4 live forecast (339.51° NNW)
    # (2) Summer monsoon SW sea-breeze test case (July/Aug, predicted near 240° SW)
    # (3) Winter continental NE wind test case (Dec, predicted near 45° NE)
    X_live_seq = x_scaler.transform(live_seq_df[features]).reshape(1, seq_len, len(features))

    months_aligned = pd.to_datetime(aligned_test_df["timestamp"]).dt.month.to_numpy()
    sw_mask = (months_aligned >= 6) & (months_aligned <= 8)
    sw_candidates = np.where(sw_mask)[0]
    sw_idx = int(sw_candidates[np.argmin(circular_error_deg(pred_angle[sw_candidates], np.full(len(sw_candidates), 240.0)))])

    ne_mask = months_aligned == 12
    ne_candidates = np.where(ne_mask)[0]
    ne_idx = int(ne_candidates[np.argmin(circular_error_deg(pred_angle[ne_candidates], np.full(len(ne_candidates), 45.0)))])

    loc_inputs = np.concatenate([X_live_seq, X_test_seq[[sw_idx]], X_test_seq[[ne_idx]]], axis=0)
    ig_ls, fxs, fbs = integrated_gradients_lstm(model, loc_inputs, output_index=sin_idx, steps=60, batch_size=3)
    ig_lc, fxc, fbc = integrated_gradients_lstm(model, loc_inputs, output_index=cos_idx, steps=60, batch_size=3)

    ig_ls_p = ig_ls * sin_scale
    ig_lc_p = ig_lc * cos_scale
    fxs_p = float(y_scaler.mean_[sin_idx]) + sin_scale * fxs
    fbs_p = float(y_scaler.mean_[sin_idx]) + sin_scale * fbs
    fxc_p = float(y_scaler.mean_[cos_idx]) + cos_scale * fxc
    fbc_p = float(y_scaler.mean_[cos_idx]) + cos_scale * fbc

    case_specs = [
        ("latest_phase4_live", "Latest Phase 4 Live Forecast", latest_ts_str, live_seq_df.iloc[-1], None),
        (
            "test_summer_monsoon_sw",
            "Test Set Summer Monsoon SW Flow",
            pd.to_datetime(aligned_test_df["timestamp"].iloc[sw_idx]).isoformat(),
            aligned_test_df.iloc[sw_idx],
            float(actual_angle[sw_idx]),
        ),
        (
            "test_winter_continental_ne",
            "Test Set Winter Continental NE Flow",
            pd.to_datetime(aligned_test_df["timestamp"].iloc[ne_idx]).isoformat(),
            aligned_test_df.iloc[ne_idx],
            float(actual_angle[ne_idx]),
        ),
    ]

    local_cases = []
    for idx_c, (cid, clabel, ts_str, obs_row, act_ang) in enumerate(case_specs):
        net_s = ig_ls_p[idx_c].sum(axis=0)
        net_c = ig_lc_p[idx_c].sum(axis=0)
        vec_mag = np.sqrt(net_s**2 + net_c**2)
        pred_deg = float(np.degrees(np.arctan2(fxs_p[idx_c], fxc_p[idx_c])) % 360.0)
        base_deg = float(np.degrees(np.arctan2(fbs_p[idx_c], fbc_p[idx_c])) % 360.0)
        err_s = float(abs((fxs_p[idx_c] - fbs_p[idx_c]) - np.sum(net_s)))
        err_c = float(abs((fxc_p[idx_c] - fbc_p[idx_c]) - np.sum(net_c)))
        items = [
            {
                "feature": feat,
                "label": pretty_feature(feat),
                "latest_hour_raw_value": float(obs_row[feat]),
                "net_ig_sin_24h": float(net_s[j]),
                "net_ig_cos_24h": float(net_c[j]),
                "vector_ig_magnitude_24h": float(vec_mag[j]),
            }
            for j, feat in enumerate(features)
        ]
        items.sort(key=lambda d: d["vector_ig_magnitude_24h"], reverse=True)
        local_cases.append(
            {
                "case_id": cid,
                "label": clabel,
                "feature_timestamp": ts_str,
                "baseline_sin": float(fbs_p[idx_c]),
                "baseline_cos": float(fbc_p[idx_c]),
                "baseline_degrees": round(base_deg, 2),
                "baseline_compass": degrees_to_compass(base_deg),
                "predicted_sin": float(fxs_p[idx_c]),
                "predicted_cos": float(fxc_p[idx_c]),
                "predicted_degrees": round(pred_deg, 2),
                "predicted_compass": degrees_to_compass(pred_deg),
                "actual_degrees_24h": round(act_ang, 2) if act_ang is not None else None,
                "actual_compass_24h": degrees_to_compass(act_ang) if act_ang is not None else None,
                "completeness_abs_err_sin": err_s,
                "completeness_abs_err_cos": err_c,
                "contributions_by_feature": items,
            }
        )

    return {
        "metric": "Wind direction",
        "unit": "degrees (via sin/cos vector)",
        "selected_model": selection_entry["model"],
        "registry_model": promotion_entry["registry_model"],
        "registry_version": promotion_entry["registry_version"],
        "selection_status": promotion_entry["status"],
        "artifact_paths": [
            str(model_path.relative_to(PROJECT_ROOT)),
            str(prep_path.relative_to(PROJECT_ROOT)),
        ],
        "artifact_md5": {
            "model": file_md5(model_path),
            "preprocessing": file_md5(prep_path),
        },
        "registry_parity_md5_match": (
            file_md5(model_path) == file_md5(registry_dir / "weather_multimetric_lstm.keras")
            and file_md5(prep_path) == file_md5(registry_dir / "weather_lstm_preprocessing.pkl")
        ),
        "model_structure": {
            "framework": "TensorFlow Keras Sequential (7-target multi-output)",
            "input_shape": [seq_len, len(features)],
            "output_shape": [len(targets)],
            "selected_output_indices": {"sin": sin_idx, "cos": cos_idx},
            "total_params": int(model.count_params()),
            "sequence_length": seq_len,
            "features": features,
        },
        "explainability_method": (
            "TensorFlow Integrated Gradients computed separately on sin (index 5) and cos (index 6) "
            "outputs (m=50 global / m=60 local, training-mean baseline) + Circular Angular Sensitivity "
            "(grouped trajectory permutation measuring mean angular shift & delta circular MAE in degrees)"
        ),
        "verification": {
            "test_sequences_evaluated": int(len(X_test_seq)),
            "test_circular_MAE_deg": test_circ_mae,
            "test_vector_RMSE": test_vec_rmse,
            "test_sin_RMSE": test_sin_rmse,
            "test_cos_RMSE": test_cos_rmse,
            "validation_vector_RMSE": float(selection_entry["validation_RMSE"]),
            "validation_vector_MAE": float(selection_entry["validation_MAE"]),
            "validation_vector_R2": float(selection_entry["validation_R2"]),
            "ig_global_sequences": ig_n,
            "ig_sin_completeness_mean_abs_err": float(np.mean(comp_err_sin)),
            "ig_sin_completeness_max_abs_err": float(np.max(comp_err_sin)),
            "ig_cos_completeness_mean_abs_err": float(np.mean(comp_err_cos)),
            "ig_cos_completeness_max_abs_err": float(np.max(comp_err_cos)),
            "perm_sequences_evaluated": perm_n,
            "perm_baseline_circular_MAE_deg": base_circ_mae_sub,
        },
        "global_importance": global_rows,
        "temporal_lag_attribution": temporal_rows,
        "temporal_lag_heatmap_24x19": ig_lag_feat_vec.tolist(),
        "local_explanations": local_cases,
    }


def explain_naive_metrics(
    selection: dict[str, Any],
    promotion: dict[str, Any],
    val_comp_df: pd.DataFrame,
    shared_state: dict[str, Any],
    test_df: pd.DataFrame,
    merged_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build exact analytical persistence explanations for Precipitation, UV, and Wind speed."""
    naive_specs = [
        ("Precipitation", "precipitation", "target_precipitation_24h", "mm"),
        ("UV", "uv_index", "target_uv_24h", "UV Index"),
        ("Wind speed", "wind_speed_10m", "target_wind_speed_24h", "km/h (historical) / m/s (live Phase 4 label)"),
    ]
    out: dict[str, Any] = {}
    for metric, feat_col, target_col, unit in naive_specs:
        sel = selection[metric]
        prom = promotion[metric]
        if sel["model"] != "Naive" or prom["status"] != "RETAIN_BASELINE":
            raise RuntimeError(f"Expected Naive RETAIN_BASELINE for {metric}, got {sel['model']} / {prom['status']}")

        sub_val = val_comp_df[val_comp_df["Metric"] == metric].sort_values("RMSE")
        val_models = [
            {
                "model": str(r["Model"]),
                "validation_MAE": float(r["MAE"]),
                "validation_RMSE": float(r["RMSE"]),
                "validation_R2": float(r["R2"]),
            }
            for _, r in sub_val.iterrows()
        ]

        y_true = test_df[target_col].to_numpy(dtype=np.float64)
        y_pred = np.maximum(0.0, test_df[feat_col].to_numpy(dtype=np.float64))
        test_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        test_mae = float(mean_absolute_error(y_true, y_pred))
        test_r2 = float(r2_score(y_true, y_pred))

        live_entry = shared_state.get("forecasts", {}).get(metric, {})
        entry: dict[str, Any] = {
            "metric": metric,
            "unit": unit,
            "selected_model": "Naive (24-hour persistence baseline)",
            "selection_status": prom["status"],
            "registered_comparison_model_not_selected": f"{prom['registered_comparison_model']} v{prom['registered_comparison_version']}",
            "formula": f"y_hat(t + 24h) = max(0, {feat_col}(t))",
            "explainability_method": "Exact Analytical Identity Attribution (Naive 24h Persistence)",
            "feature_attribution": [
                {
                    "feature": feat_col,
                    "label": pretty_feature(feat_col),
                    "lag": "t-0h (current observation)",
                    "attribution_share_pct": 100.0,
                    "exact_derivative": 1.0,
                },
                {
                    "feature": "all_other_features_and_lags",
                    "label": "All Other Features & Earlier Lags",
                    "lag": "all",
                    "attribution_share_pct": 0.0,
                    "exact_derivative": 0.0,
                },
            ],
            "why_naive_retained": prom["reason"],
            "validation_comparison": val_models,
            "verification": {
                "validation_RMSE": float(sel["validation_RMSE"]),
                "validation_MAE": float(sel["validation_MAE"]),
                "validation_R2": float(sel["validation_R2"]),
                "test_RMSE": test_rmse,
                "test_MAE": test_mae,
                "test_R2": test_r2,
                "exact_identity_completeness_error": 0.0,
            },
            "latest_phase4_live_forecast": {
                "feature_timestamp": live_entry.get("feature_timestamp"),
                "target_timestamp": live_entry.get("target_timestamp"),
                "current_observed_value": live_entry.get("metadata", {}).get("current_observed_value"),
                "forecast_value": live_entry.get("forecast_value"),
                "phase4_reported_unit": live_entry.get("unit"),
                "comparison_model_prediction_not_used": live_entry.get("metadata", {}).get(
                    "comparison_model_prediction"
                ),
            },
        }
        if metric == "Wind speed":
            entry["unit_inconsistency_note"] = {
                "historical_training_testing_unit": "km/h (Open-Meteo archive)",
                "historical_test_stats": {
                    "min": float(test_df["wind_speed_10m"].min()),
                    "median": float(test_df["wind_speed_10m"].median()),
                    "mean": round(float(test_df["wind_speed_10m"].mean()), 4),
                    "max": float(test_df["wind_speed_10m"].max()),
                },
                "live_merged_data_unit": "m/s (OpenWeatherMap metric API)",
                "live_merged_data_stats": {
                    "min": float(merged_df["wind_speed"].min()),
                    "median": float(merged_df["wind_speed"].median()),
                    "mean": round(float(merged_df["wind_speed"].mean()), 4),
                    "max": float(merged_df["wind_speed"].max()),
                },
                "impact_assessment": (
                    "The Phase 4 Naive Wind Speed forecast passes live OpenWeatherMap wind_speed (m/s) "
                    "directly with unit label 'm/s', which is self-consistent for the Naive Wind Speed "
                    "output itself. However, phase4/feature_adapter.py maps live 'wind_speed' (m/s) directly "
                    "to 'wind_speed_10m' without a 3.6x km/h conversion, so ML models trained on Open-Meteo "
                    "km/h wind_speed_10m (AQI LSTM, Temperature/Humidity SARIMAX, Rain RF, Wind Direction LSTM) "
                    "receive live wind speeds scaled ~3.6x lower than their training distribution. Documented "
                    "here for transparency without modifying Phase 4 code."
                ),
            }
        out[metric] = entry
    return out


# ---------------------------------------------------------------------------
# Plotting functions (dashboard-ready PNGs)
# ---------------------------------------------------------------------------


def plot_01_overview(summary: dict[str, Any]) -> None:
    rows = [
        ("1. AQI", "LSTM (aqi_lstm v1)", "Integrated Gradients +\nGrouped Perm. Imp.",
         summary["models"]["AQI"]["global_importance"][0]["label"], "ML Champion"),
        ("2. Temperature", "SARIMAX(0,0,0) v2", "Exact Linear Contrib. +\nPerm. Importance",
         summary["models"]["Temperature"]["global_importance"][0]["label"], "ML Champion"),
        ("3a. Precipitation (mm)", "Naive 24h Persistence", "Exact Identity\n(100% current precip)",
         "Precipitation (lag 0h)", "Baseline Retained"),
        ("3b. Rain Probability", "Random Forest v1\n(prob. winner)", "Saabas Tree-Path (not\nTreeSHAP) + PR-AUC Perm.",
         summary["models"]["Rain probability"]["global_importance"][0]["label"], "ML Champion (Prob.)"),
        ("4. Humidity", "SARIMAX(0,0,0) v1", "Exact Linear Contrib. +\nPerm. Importance",
         summary["models"]["Humidity"]["global_importance"][0]["label"], "ML Champion"),
        ("5. UV Index", "Naive 24h Persistence", "Exact Identity\n(100% current UV)",
         "UV Index (lag 0h)", "Baseline Retained"),
        ("6a. Wind Speed", "Naive 24h Persistence", "Exact Identity\n(100% current wind spd)",
         "Wind Speed (lag 0h)", "Baseline Retained"),
        ("6b. Wind Direction", "Multi-Target LSTM v1\n(sin & cos heads)", "Integrated Gradients +\nCircular Ang. Sensitivity",
         summary["models"]["Wind direction"]["global_importance"][0]["label"], "ML Champion"),
    ]

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    ax.axis("off")
    col_labels = [
        "Forecast Metric\n(6 Brief / 8 Sub-Targets)",
        "Selected Model\n(Verified)",
        "Explainability Method",
        "Top Global Driver",
        "Selection Status",
    ]
    cell_colors = []
    for r in rows:
        bg = "#EDF7ED" if "Champion" in r[4] else "#FFF8E1"
        cell_colors.append(["#F8FAFC", "#FFFFFF", "#FFFFFF", "#FFFFFF", bg])

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        colWidths=[0.20, 0.18, 0.24, 0.21, 0.17],
        cellColours=cell_colors,
        colColours=[PALETTE["navy"]] * 5,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.0)
    table.scale(1.0, 2.05)

    for (row_i, col_i), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if row_i == 0:
            cell.set_text_props(color="white", weight="bold")
        elif col_i == 0:
            cell.set_text_props(weight="bold", color=PALETTE["navy"])
        elif col_i == 4:
            txt_c = PALETTE["green"] if "Champion" in rows[row_i - 1][4] else PALETTE["amber"]
            cell.set_text_props(weight="bold", color=txt_c)

    ax.set_title(
        "AgentWeather Phase 6 — Verified Model Provenance & Explainability Architecture",
        fontsize=13,
        weight="bold",
        color=PALETTE["navy"],
        pad=14,
    )
    fig.text(
        0.5,
        0.02,
        "All models reconciled against multimetric_results/final_model_selection.json & promotion_review.json. Attributions reflect model reliance, not causal effects.",
        ha="center",
        fontsize=8.5,
        color=PALETTE["slate"],
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(PLOTS_DIR / "01_model_selection_explainability_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_02_aqi_lstm_global_temporal(aqi_res: dict[str, Any]) -> None:
    gi = aqi_res["global_importance"]
    labels = [r["label"] for r in gi][::-1]
    perm_m = [r["perm_delta_rmse_mean"] for r in gi][::-1]
    perm_s = [r["perm_delta_rmse_std"] for r in gi][::-1]
    ig_abs = [r["ig_mean_abs_net_24h_aqi"] for r in gi][::-1]

    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.32)

    # Panel A: Grouped Permutation Importance
    ax1 = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(labels))
    ax1.barh(y_pos, perm_m, xerr=perm_s, color=PALETTE["navy"], alpha=0.9, capsize=3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Increase in Test RMSE (US AQI) when Feature Trajectory Permuted")
    ax1.set_title("A. Grouped Permutation Importance (N=1,500, 5 repeats)", weight="bold")

    # Panel B: Global Integrated Gradients
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.barh(y_pos, ig_abs, color=PALETTE["teal"], alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Mean |24h Net Integrated Gradients| (US AQI)")
    ax2.set_title("B. Global Integrated Gradients Attribution (N=250, m=50)", weight="bold")

    # Panel C: 24-hour Temporal Lag Heatmap (features x lags)
    ax3 = fig.add_subplot(gs[1, 0])
    heat = np.asarray(aqi_res["temporal_lag_heatmap_24x8"]).T  # (8, 24)
    feat_names = [pretty_feature(f) for f in aqi_res["model_structure"]["features"]]
    im = ax3.imshow(heat, aspect="auto", cmap="YlGnBu")
    ax3.set_yticks(np.arange(len(feat_names)))
    ax3.set_yticklabels(feat_names)
    tick_pos = [0, 5, 11, 17, 23]
    ax3.set_xticks(tick_pos)
    ax3.set_xticklabels([f"t-{23 - p}h" for p in tick_pos])
    ax3.set_xlabel("Lookback Lag Hour (t-23h oldest → t-0h latest observation)")
    ax3.set_title("C. Temporal Lag × Feature Attribution Heatmap (Mean |IG|)", weight="bold")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    cbar.set_label("Mean |IG| (US AQI)")

    # Panel D: Total Lag Share Profile
    ax4 = fig.add_subplot(gs[1, 1])
    lags = [r["lag_label"] for r in aqi_res["temporal_lag_attribution"]]
    shares = [r["share_of_total_pct"] for r in aqi_res["temporal_lag_attribution"]]
    x_l = np.arange(len(lags))
    ax4.bar(x_l, shares, color=PALETTE["amber"], alpha=0.9)
    ax4.set_xticks(tick_pos)
    ax4.set_xticklabels([lags[p] for p in tick_pos])
    ax4.set_xlabel("Lookback Lag Hour")
    ax4.set_ylabel("Share of Total Stepwise |IG| (%)")
    ax4.set_title("D. 24-Hour Temporal Lookback Importance Profile", weight="bold")

    fig.suptitle(
        f"AQI 24h LSTM (aqi_lstm v1) — Global Feature & 24-Hour Temporal Lag Attribution\n"
        f"(Test RMSE={aqi_res['verification']['test_RMSE']:.2f} | IG Mean Completeness Error={aqi_res['verification']['ig_global_completeness_mean_abs_err_aqi']:.3f} AQI)",
        fontsize=12,
        weight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    plt.subplots_adjust(top=0.88)
    fig.savefig(PLOTS_DIR / "02_aqi_lstm_global_and_temporal.png", bbox_inches="tight")
    plt.close(fig)


def plot_03_aqi_lstm_local(aqi_res: dict[str, Any]) -> None:
    cases = aqi_res["local_explanations"][:2]  # Latest Phase 4 + Peak AQI
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    for ax, case in zip(axes, cases):
        items = case["contributions_by_feature"][::-1]
        lbls = [f"{it['label']}\n(obs={it['latest_hour_raw_value']:.1f})" for it in items]
        vals = [it["net_ig_contribution_24h"] for it in items]
        colors = [PALETTE["crimson"] if v >= 0 else PALETTE["teal"] for v in vals]

        y = np.arange(len(lbls))
        ax.barh(y, vals, color=colors, alpha=0.9)
        ax.axvline(0.0, color="black", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=8.5)
        ax.set_xlabel("Net 24h Integrated Gradients Contribution (US AQI)")
        act_txt = f" | Actual 24h={case['actual_target_24h']:.1f}" if case["actual_target_24h"] is not None else ""
        ax.set_title(
            f"{case['label']} ({case['feature_timestamp'][:16]})\n"
            f"Baseline={case['baseline_prediction_aqi']:.1f} → Pred={case['prediction_aqi']:.1f} AQI{act_txt}\n"
            f"(IG completeness err={case['completeness_abs_error_aqi']:.3f} AQI)",
            fontsize=9.5,
            weight="bold",
        )

    fig.suptitle(
        "AQI LSTM — Local Integrated Gradients Explanations (Red = Pushes Forecast Up, Teal = Pulls Down)",
        fontsize=12,
        weight="bold",
        color=PALETTE["navy"],
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_aqi_lstm_local_explanations.png", bbox_inches="tight")
    plt.close(fig)


def plot_04_sarimax_global(temp_res: dict[str, Any], hum_res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))

    for row_i, res in enumerate([temp_res, hum_res]):
        gi = res["global_importance"][::-1]
        lbls = [r["label"] for r in gi]
        mean_abs = [r["mean_abs_linear_contribution"] for r in gi]
        signed_sd = [r["effect_per_1sd_physical"] for r in gi]
        perm_rmse = [r["perm_delta_rmse_mean"] for r in gi]
        perm_std = [r["perm_delta_rmse_std"] for r in gi]
        y = np.arange(len(lbls))

        ax_l = axes[row_i, 0]
        colors_sd = [PALETTE["crimson"] if v >= 0 else PALETTE["teal"] for v in signed_sd]
        ax_l.barh(y, signed_sd, color=colors_sd, alpha=0.9)
        ax_l.axvline(0.0, color="black", linewidth=0.9)
        ax_l.set_yticks(y)
        ax_l.set_yticklabels(lbls, fontsize=8.5)
        ax_l.set_xlabel(f"Exact Linear Effect per +1 SD ({res['unit']})")
        ax_l.set_title(
            f"{res['metric']} SARIMAX(0,0,0) — Signed Standardized Effect ({res['unit']}/SD)",
            weight="bold",
        )

        ax_r = axes[row_i, 1]
        ax_r.barh(y, perm_rmse, xerr=perm_std, color=PALETTE["navy"], alpha=0.88, capsize=3, label="Perm ΔRMSE")
        ax_r.scatter(mean_abs, y, color=PALETTE["amber"], zorder=5, s=36, label=f"Mean |Contrib| ({res['unit']})")
        ax_r.set_yticks(y)
        ax_r.set_yticklabels(lbls, fontsize=8.5)
        ax_r.set_xlabel(f"Magnitude ({res['unit']})")
        ax_r.set_title(
            f"{res['metric']} — Test Permutation ΔRMSE & Mean |Linear Contribution|",
            weight="bold",
        )
        ax_r.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Temperature & Humidity SARIMAX(0,0,0) — Exact Linear Global Feature Contributions\n"
        "(Verified exact linear equivalence max |get_forecast - linear| = 0.00e+00)",
        fontsize=12.5,
        weight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "04_sarimax_temperature_humidity_global.png", bbox_inches="tight")
    plt.close(fig)


def plot_05_sarimax_local(temp_res: dict[str, Any], hum_res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.0))
    panels = [
        (axes[0, 0], temp_res["local_explanations"][0], "Temperature"),
        (axes[0, 1], temp_res["local_explanations"][1], "Temperature"),
        (axes[1, 0], hum_res["local_explanations"][0], "Humidity"),
        (axes[1, 1], hum_res["local_explanations"][1], "Humidity"),
    ]

    for ax, case, mname in panels:
        items = case["contributions"][:8][::-1]  # Top 8 contributors
        lbls = [f"{it['label']}\n(val={it['raw_value']:.2f}, z={it['z_score']:+.2f})" for it in items]
        vals = [it["contribution"] for it in items]
        colors = [PALETTE["crimson"] if v >= 0 else PALETTE["teal"] for v in vals]
        y = np.arange(len(lbls))
        ax.barh(y, vals, color=colors, alpha=0.9)
        ax.axvline(0.0, color="black", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=8.2)
        ax.set_xlabel(f"Exact Linear Contribution ({case['unit']})")
        act_str = f" | Actual={case['actual_target_24h']:.2f}" if case["actual_target_24h"] is not None else ""
        ax.set_title(
            f"{mname}: {case['label']} ({case['feature_timestamp'][:16]})\n"
            f"Baseline={case['baseline_value']:.2f} → Pred={case['prediction']:.2f} {case['unit']}{act_str}",
            fontsize=9.5,
            weight="bold",
        )

    fig.suptitle(
        "Temperature & Humidity SARIMAX — Exact Additive Local Contributions (Top 8 Features per Case)",
        fontsize=12.5,
        weight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOTS_DIR / "05_sarimax_local_waterfalls.png", bbox_inches="tight")
    plt.close(fig)


def plot_06_rain_rf(rain_res: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(14.5, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.35)

    # Panel A: Global PR-AUC Permutation Importance (top 12)
    gi = rain_res["global_importance"][:12][::-1]
    lbls = [r["label"] for r in gi]
    pr_m = [r["perm_delta_pr_auc_mean"] for r in gi]
    pr_s = [r["perm_delta_pr_auc_std"] for r in gi]
    y = np.arange(len(lbls))

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.barh(y, pr_m, xerr=pr_s, color=PALETTE["navy"], alpha=0.9, capsize=3)
    ax1.axvline(0.0, color="black", linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.5)
    ax1.set_xlabel("Drop in Test PR-AUC when Feature Permuted (5 repeats)")
    ax1.set_title("A. Test Permutation Importance (PR-AUC, N=5,223)", weight="bold")

    # Panel B: Mean |Saabas Tree-Path| vs Gini MDI (top 12 by Saabas)
    gi_s = sorted(rain_res["global_importance"], key=lambda d: d["mean_abs_saabas_tree_path"], reverse=True)[:12][::-1]
    lbls_s = [r["label"] for r in gi_s]
    saab_v = [r["mean_abs_saabas_tree_path"] for r in gi_s]
    y_s = np.arange(len(lbls_s))

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.barh(y_s, saab_v, color=PALETTE["purple"], alpha=0.88)
    ax2.set_yticks(y_s)
    ax2.set_yticklabels(lbls_s, fontsize=8.5)
    ax2.set_xlabel("Mean |Saabas Tree-Path Attribution| (Probability Units)")
    ax2.set_title("B. Global Saabas Tree-Path Attribution (NOT TreeSHAP)", weight="bold")

    # Panel C & D: Local Tree-Path Explanations (Latest Dry Live vs Peak Monsoon Rain)
    for col_i, case in enumerate([rain_res["local_explanations"][0], rain_res["local_explanations"][1]]):
        ax = fig.add_subplot(gs[1, col_i])
        items = case["contributions"][:10][::-1]
        c_lbls = [f"{it['label']} ({it['raw_value']:.2f})" for it in items]
        c_vals = [it["tree_path_contribution"] for it in items]
        colors = [PALETTE["crimson"] if v >= 0 else PALETTE["teal"] for v in c_vals]
        yc = np.arange(len(c_lbls))
        ax.barh(yc, c_vals, color=colors, alpha=0.9)
        ax.axvline(0.0, color="black", linewidth=0.9)
        ax.set_yticks(yc)
        ax.set_yticklabels(c_lbls, fontsize=8.2)
        ax.set_xlabel("Saabas Tree-Path Probability Contribution (NOT TreeSHAP)")
        act_txt = f" | Actual={case['actual_rain_24h']}" if case["actual_rain_24h"] is not None else ""
        panel_letter = "C" if col_i == 0 else "D"
        ax.set_title(
            f"{panel_letter}. {case['label']} ({case['feature_timestamp'][:16]})\n"
            f"Root Base={case['tree_path_root_baseline_prob']:.3f} → Pred={case['predicted_probability']:.4f} "
            f"({case['predicted_percentage']:.2f}%){act_txt}",
            fontsize=9.2,
            weight="bold",
        )

    fig.suptitle(
        "Rain Probability Random Forest (rain_probability_rf v1 — Confirmed Selected for Probability)\n"
        "Saabas Tree-Path Attribution (Exact Additive Path Decomposition, NOT Exact TreeSHAP) & PR-AUC Permutation",
        fontsize=11.8,
        weight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    plt.subplots_adjust(top=0.89)
    fig.savefig(PLOTS_DIR / "06_rain_rf_global_and_local.png", bbox_inches="tight")
    plt.close(fig)


def plot_07_wind_dir_global_temporal(wd_res: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(14.5, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.1], hspace=0.40, wspace=0.35)

    # Panel A: Circular Angular Sensitivity (top 12)
    gi = wd_res["global_importance"][:12][::-1]
    lbls = [r["label"] for r in gi]
    ang_shift = [r["mean_angular_shift_deg"] for r in gi]
    ang_std = [r["mean_angular_shift_deg_std"] for r in gi]
    delta_mae = [r["perm_delta_circular_mae_deg"] for r in gi]
    y = np.arange(len(lbls))

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.barh(y, ang_shift, xerr=ang_std, color=PALETTE["navy"], alpha=0.88, capsize=3, label="Mean Angular Shift (°)")
    ax1.scatter(delta_mae, y, color=PALETTE["amber"], zorder=5, s=36, label="Δ Circular MAE (°)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.5)
    ax1.set_xlabel("Degrees (°)")
    ax1.set_title("A. Circular Angular Sensitivity (Grouped Perm., N=1,200)", weight="bold")
    ax1.legend(loc="lower right", fontsize=8.3)

    # Panel B: Global IG on sin vs cos heads (top 12 by vector magnitude)
    gi_ig = sorted(wd_res["global_importance"], key=lambda d: d["ig_mean_vector_magnitude_24h"], reverse=True)[:12][::-1]
    lbls_ig = [r["label"] for r in gi_ig]
    sin_v = [r["ig_mean_abs_sin_24h"] for r in gi_ig]
    cos_v = [r["ig_mean_abs_cos_24h"] for r in gi_ig]
    yi = np.arange(len(lbls_ig))

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.barh(yi - 0.18, sin_v, height=0.35, color=PALETTE["teal"], label="sin(θ) Head Mean |IG|")
    ax2.barh(yi + 0.18, cos_v, height=0.35, color=PALETTE["crimson"], label="cos(θ) Head Mean |IG|")
    ax2.set_yticks(yi)
    ax2.set_yticklabels(lbls_ig, fontsize=8.5)
    ax2.set_xlabel("Mean |24h Net Integrated Gradients| (sin/cos units)")
    ax2.set_title("B. Global Integrated Gradients: sin(θ) vs cos(θ) Heads", weight="bold")
    ax2.legend(loc="lower right", fontsize=8.3)

    # Panel C: 24-hour Temporal Lag Heatmap (top 10 features by vector IG)
    ax3 = fig.add_subplot(gs[1, 0])
    all_feats = wd_res["model_structure"]["features"]
    top10_feats = [r["feature"] for r in sorted(wd_res["global_importance"], key=lambda d: d["ig_mean_vector_magnitude_24h"], reverse=True)[:10]]
    top10_idx = [all_feats.index(f) for f in top10_feats]
    heat_full = np.asarray(wd_res["temporal_lag_heatmap_24x19"])  # (24, 19)
    heat_top10 = heat_full[:, top10_idx].T  # (10, 24)
    im = ax3.imshow(heat_top10, aspect="auto", cmap="PuBuGn")
    ax3.set_yticks(np.arange(len(top10_feats)))
    ax3.set_yticklabels([pretty_feature(f) for f in top10_feats], fontsize=8.5)
    tick_pos = [0, 5, 11, 17, 23]
    ax3.set_xticks(tick_pos)
    ax3.set_xticklabels([f"t-{23 - p}h" for p in tick_pos])
    ax3.set_xlabel("Lookback Lag Hour (t-23h oldest → t-0h latest)")
    ax3.set_title("C. Temporal Lag × Top-10 Feature Vector IG Heatmap", weight="bold")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    cbar.set_label("Mean Vector IG")

    # Panel D: Total Lag Share Profile
    ax4 = fig.add_subplot(gs[1, 1])
    lags = [r["lag_label"] for r in wd_res["temporal_lag_attribution"]]
    shares = [r["share_of_total_pct"] for r in wd_res["temporal_lag_attribution"]]
    ax4.bar(np.arange(len(lags)), shares, color=PALETTE["amber"], alpha=0.9)
    ax4.set_xticks(tick_pos)
    ax4.set_xticklabels([lags[p] for p in tick_pos])
    ax4.set_xlabel("Lookback Lag Hour")
    ax4.set_ylabel("Share of Total Stepwise Vector IG (%)")
    ax4.set_title("D. 24-Hour Temporal Lookback Importance Profile", weight="bold")

    fig.suptitle(
        f"Wind Direction LSTM (weather_multimetric_lstm v1) — Circular Sensitivity, IG (sin/cos) & Lag Profile\n"
        f"(Test Circular MAE={wd_res['verification']['test_circular_MAE_deg']:.2f}° | Vector RMSE={wd_res['verification']['test_vector_RMSE']:.4f})",
        fontsize=12,
        weight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    plt.subplots_adjust(top=0.89)
    fig.savefig(PLOTS_DIR / "07_wind_direction_lstm_global_and_temporal.png", bbox_inches="tight")
    plt.close(fig)


def plot_08_wind_dir_local(wd_res: dict[str, Any]) -> None:
    cases = wd_res["local_explanations"]  # 3 cases: live, summer SW, winter NE
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))

    for ax, case in zip(axes, cases):
        items = case["contributions_by_feature"][:8][::-1]
        lbls = [it["label"] for it in items]
        sin_c = [it["net_ig_sin_24h"] for it in items]
        cos_c = [it["net_ig_cos_24h"] for it in items]
        y = np.arange(len(lbls))

        ax.barh(y - 0.18, sin_c, height=0.34, color=PALETTE["teal"], label="sin(θ) IG")
        ax.barh(y + 0.18, cos_c, height=0.34, color=PALETTE["crimson"], label="cos(θ) IG")
        ax.axvline(0.0, color="black", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=8.2)
        ax.set_xlabel("Signed 24h Net IG (sin / cos)")
        act_txt = (
            f"\nActual: {case['actual_degrees_24h']:.1f}° ({case['actual_compass_24h']})"
            if case["actual_degrees_24h"] is not None
            else ""
        )
        ax.set_title(
            f"{case['label']}\n({case['feature_timestamp'][:16]})\n"
            f"Base {case['baseline_degrees']:.0f}° ({case['baseline_compass']}) → "
            f"Pred {case['predicted_degrees']:.1f}° ({case['predicted_compass']}){act_txt}",
            fontsize=8.8,
            weight="bold",
        )
        ax.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Wind Direction LSTM — Local Integrated Gradients for sin(θ) & cos(θ) Vector Heads (Top 8 Features)",
        fontsize=12,
        weight="bold",
        color=PALETTE["navy"],
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "08_wind_direction_lstm_local_explanations.png", bbox_inches="tight")
    plt.close(fig)


def plot_09_naive_baselines(naive_res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    metrics = ["Precipitation", "UV", "Wind speed"]

    for ax, m in zip(axes, metrics):
        entry = naive_res[m]
        vc = entry["validation_comparison"]
        m_names = [r["model"] for r in vc]
        rmses = [r["validation_RMSE"] for r in vc]
        colors = [PALETTE["green"] if n == "Naive" else PALETTE["slate"] for n in m_names]

        x = np.arange(len(m_names))
        bars = ax.bar(x, rmses, color=colors, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(m_names)
        ax.set_ylabel("Validation RMSE (Lower = Better)")
        ax.set_title(
            f"{m} — RETAIN_BASELINE\nExact 24h Persistence: 100% Current Obs (t-0h)",
            fontsize=9.5,
            weight="bold",
        )
        for bar, val in zip(bars, rmses):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val,
                f"{val:.4f}" if val < 1.0 else f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )

    fig.suptitle(
        "Transparent Naive 24-Hour Persistence Baselines — Validation RMSE Justification\n"
        "(Precipitation, UV, and Wind Speed: ŷ(t+24h) = max(0, x(t)); 100% weight on lag-0 observation)",
        fontsize=11.5,
        weight="bold",
        color=PALETTE["navy"],
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "09_naive_persistence_baselines.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.time()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=== AgentWeather Phase 6 Explainability Pipeline ===", flush=True)

    # 1. Load authoritative selection, promotion, validation, and Phase 4 metadata
    with open(PROJECT_ROOT / "multimetric_results" / "final_model_selection.json", "r", encoding="utf-8") as f:
        selection = json.load(f)
    with open(PROJECT_ROOT / "multimetric_results" / "promotion_review.json", "r", encoding="utf-8") as f:
        promotion = json.load(f)
    with open(PROJECT_ROOT / "multimetric_results" / "rain_classifier_monsoon_candidate.json", "r", encoding="utf-8") as f:
        rain_meta = json.load(f)
    with open(PROJECT_ROOT / "phase4_storage" / "shared_state.json", "r", encoding="utf-8") as f:
        shared_state = json.load(f)
    val_comp_df = pd.read_csv(PROJECT_ROOT / "multimetric_results" / "final_validation_comparison.csv")

    # 2. Load existing datasets read-only
    print("Loading existing datasets (read-only)...", flush=True)
    aqi_train_df = pd.read_csv(PROJECT_ROOT / "training_data.csv")
    aqi_test_df = pd.read_csv(PROJECT_ROOT / "testing_data.csv")
    mm_train_df = add_calendar_features(pd.read_csv(PROJECT_ROOT / "multi_metric_training_data.csv"))
    mm_test_df = add_calendar_features(pd.read_csv(PROJECT_ROOT / "multi_metric_testing_data.csv"))
    merged_df = pd.read_csv(PROJECT_ROOT / "merged_data.csv")

    # Prepare live latest snapshot using exact Phase 4 feature adapter (in memory)
    w_prep = joblib.load(PROJECT_ROOT / "multimetric_models" / "weather_lstm_preprocessing.pkl")
    ref_medians = dict(w_prep.get("feature_medians", {}))
    live_transformed = transform_live_features_in_memory(merged_df, reference_medians=ref_medians)
    latest_row_df = live_transformed.iloc[[-1]].copy()
    live_seq_df = live_transformed.iloc[-LSTM_SEQUENCE_LENGTH:].copy()
    latest_ts_str = pd.to_datetime(latest_row_df["timestamp"].iloc[0]).isoformat()

    # 3. Explain each selected model
    print("[1/5] Explaining Temperature & Humidity SARIMAX(0,0,0)...", flush=True)
    temp_res = explain_sarimax_metric(
        metric_name="Temperature",
        unit="°C",
        artifact_path=PROJECT_ROOT / "multimetric_models" / "temperature_sarimax.pkl",
        registry_path=PROJECT_ROOT / "registry_artifacts" / "temperature_sarimax" / "temperature_sarimax.pkl",
        selection_entry=selection["Temperature"],
        promotion_entry=promotion["Temperature"],
        train_df=mm_train_df,
        test_df=mm_test_df,
        latest_row_df=latest_row_df,
        latest_ts_str=latest_ts_str,
        clip_bounds=None,
    )
    hum_res = explain_sarimax_metric(
        metric_name="Humidity",
        unit="%",
        artifact_path=PROJECT_ROOT / "multimetric_models" / "humidity_sarimax.pkl",
        registry_path=PROJECT_ROOT / "registry_artifacts" / "humidity_sarimax" / "humidity_sarimax.pkl",
        selection_entry=selection["Humidity"],
        promotion_entry=promotion["Humidity"],
        train_df=mm_train_df,
        test_df=mm_test_df,
        latest_row_df=latest_row_df,
        latest_ts_str=latest_ts_str,
        clip_bounds=(0.0, 100.0),
    )

    print("[2/5] Reconciling & explaining Rain Probability Random Forest...", flush=True)
    rain_res = explain_rain_rf(
        artifact_path=PROJECT_ROOT / "multimetric_models" / "rain_classifier_rf.pkl",
        registry_path=PROJECT_ROOT / "registry_artifacts" / "rain_probability_rf" / "rain_classifier_rf.pkl",
        selection_entry=selection["Rain probability"],
        promotion_entry=promotion["Rain probability"],
        rain_meta=rain_meta,
        test_df=mm_test_df,
        latest_row_df=latest_row_df,
        latest_ts_str=latest_ts_str,
    )

    print("[3/5] Explaining AQI LSTM (Integrated Gradients + Grouped Permutation)...", flush=True)
    aqi_res = explain_aqi_lstm(
        model_path=PROJECT_ROOT / "lstm_aqi_final.keras",
        x_scaler_path=PROJECT_ROOT / "lstm_feature_scaler.pkl",
        y_scaler_path=PROJECT_ROOT / "lstm_target_scaler.pkl",
        registry_dir=PROJECT_ROOT / "registry_artifacts" / "aqi_lstm",
        selection_entry=selection["AQI"],
        promotion_entry=promotion["AQI"],
        train_df=aqi_train_df,
        test_df=aqi_test_df,
        live_seq_df=live_seq_df,
        latest_ts_str=latest_ts_str,
    )

    print("[4/5] Explaining Wind Direction LSTM (IG sin/cos + Circular Angular Sensitivity)...", flush=True)
    wd_res = explain_wind_direction_lstm(
        model_path=PROJECT_ROOT / "multimetric_models" / "weather_multimetric_lstm.keras",
        prep_path=PROJECT_ROOT / "multimetric_models" / "weather_lstm_preprocessing.pkl",
        registry_dir=PROJECT_ROOT / "registry_artifacts" / "weather_multimetric_lstm",
        selection_entry=selection["Wind direction"],
        promotion_entry=promotion["Wind direction"],
        test_df=mm_test_df,
        live_seq_df=live_seq_df,
        latest_ts_str=latest_ts_str,
    )

    print("[5/5] Building Transparent Naive Persistence Attributions (Precipitation, UV, Wind speed)...", flush=True)
    naive_res = explain_naive_metrics(
        selection=selection,
        promotion=promotion,
        val_comp_df=val_comp_df,
        shared_state=shared_state,
        test_df=mm_test_df,
        merged_df=merged_df,
    )

    # Verify latest live predictions match phase4_storage/shared_state.json
    live_parity = {
        "AQI": abs(aqi_res["local_explanations"][0]["prediction_aqi"] - float(shared_state["forecasts"]["AQI"]["forecast_value"])),
        "Temperature": abs(temp_res["local_explanations"][0]["prediction"] - float(shared_state["forecasts"]["Temperature"]["forecast_value"])),
        "Humidity": abs(hum_res["local_explanations"][0]["prediction"] - float(shared_state["forecasts"]["Humidity"]["forecast_value"])),
        "Rain probability": abs(rain_res["local_explanations"][0]["predicted_probability"] - float(shared_state["forecasts"]["Rain probability"]["forecast_value"])),
        "Wind direction_deg": abs(wd_res["local_explanations"][0]["predicted_degrees"] - float(shared_state["forecasts"]["Wind direction"]["forecast_value"])),
    }

    # Assemble master dashboard payload
    summary: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "random_seed": RANDOM_SEED,
            "latest_phase4_feature_timestamp": latest_ts_str,
            "latest_phase4_run_id": shared_state.get("run_id"),
            "attribution_vs_causation_notice": (
                "All explanations quantify how each trained model's predictions respond to its input "
                "features (statistical attribution/sensitivity). They do not establish physical or "
                "meteorological causation."
            ),
            "installed_packages_note": (
                "Executed with zero new dependencies using already-installed TensorFlow 2.21.0, "
                "Keras 3.12.4, scikit-learn 1.7.2, statsmodels 0.15.0, NumPy, Pandas, and Matplotlib. "
                "External `shap` and `lime` libraries are not installed in this environment."
            ),
            "live_phase4_prediction_parity_abs_diff": live_parity,
        },
        "models": {
            "AQI": aqi_res,
            "Temperature": temp_res,
            "Humidity": hum_res,
            "Rain probability": rain_res,
            "Wind direction": wd_res,
        },
        "naive_baselines": naive_res,
        "limitations": [
            "Attribution is not causation: feature contributions measure model sensitivity to correlated meteorological/pollutant inputs.",
            "Rain Probability Saabas tree-path attribution is exact additive decision-path decomposition across all 150 trees, NOT exact coalition-averaged TreeSHAP (shap is not installed).",
            "Rain Probability binary classification nuance: RF wins on probability RMSE (0.2148 vs 0.2718) and PR-AUC (0.2083 vs 0.1304) and is the active registered champion (rain_probability_rf v1), whereas Naive 24h persistence narrowly leads on thresholded binary F1 (0.3057 vs 0.3002 at threshold 0.15).",
            "Wind speed unit inconsistency (documented without modifying Phase 4): historical Open-Meteo wind_speed_10m is stored in km/h (test mean 11.08 km/h), while live OpenWeatherMap wind_speed in merged_data.csv is in m/s (mean 3.74 m/s) and mapped directly to wind_speed_10m in phase4/feature_adapter.py without a 3.6x conversion.",
            "LSTM Integrated Gradients uses a zero standardized baseline (training-set mean across all 24 lags) and m=50/60 trapezoidal steps on CPU; small residual completeness error (<0.5% typically) reflects finite numerical integration.",
            "Grouped permutation importance permutes an entire 24h feature trajectory across sequences to preserve within-window temporal smoothness, but correlated features (e.g., us_aqi vs pm2_5/aqi_rolling_mean_24h, or temperature_2m vs pressure_msl) share predictive signal, which can attenuate single-feature permutation drops.",
        ],
    }

    # Validate finiteness before writing anything
    assert_all_finite(summary)

    # Save CSV tables
    print("Writing dashboard-ready CSV tables...", flush=True)
    pd.DataFrame(aqi_res["global_importance"]).to_csv(TABLES_DIR / "global_importance_aqi_lstm.csv", index=False)
    pd.DataFrame(temp_res["global_importance"]).to_csv(TABLES_DIR / "global_importance_temperature_sarimax.csv", index=False)
    pd.DataFrame(hum_res["global_importance"]).to_csv(TABLES_DIR / "global_importance_humidity_sarimax.csv", index=False)
    pd.DataFrame(rain_res["global_importance"]).to_csv(TABLES_DIR / "global_importance_rain_probability_rf.csv", index=False)
    pd.DataFrame(wd_res["global_importance"]).to_csv(TABLES_DIR / "global_importance_wind_direction_lstm.csv", index=False)
    pd.DataFrame(aqi_res["temporal_lag_attribution"]).to_csv(TABLES_DIR / "lstm_temporal_lag_aqi.csv", index=False)
    pd.DataFrame(wd_res["temporal_lag_attribution"]).to_csv(TABLES_DIR / "lstm_temporal_lag_wind_direction.csv", index=False)

    # Provenance summary table
    prov_rows = [
        {
            "brief_metric": "Air Quality Index (AQI)",
            "selection_key": "AQI",
            "selected_model": aqi_res["selected_model"],
            "registry_model": f"{aqi_res['registry_model']} v{aqi_res['registry_version']}",
            "status": aqi_res["selection_status"],
            "validation_RMSE": aqi_res["verification"]["validation_RMSE"],
            "test_RMSE": aqi_res["verification"]["test_RMSE"],
            "explainability_method": "TF Integrated Gradients + Grouped Permutation Importance",
            "top_global_feature": aqi_res["global_importance"][0]["feature"],
        },
        {
            "brief_metric": "Temperature",
            "selection_key": "Temperature",
            "selected_model": temp_res["selected_model"],
            "registry_model": f"{temp_res['registry_model']} v{temp_res['registry_version']}",
            "status": temp_res["selection_status"],
            "validation_RMSE": temp_res["verification"]["validation_RMSE"],
            "test_RMSE": temp_res["verification"]["test_RMSE"],
            "explainability_method": "Exact Linear Contribution + Permutation Importance",
            "top_global_feature": temp_res["global_importance"][0]["feature"],
        },
        {
            "brief_metric": "Humidity",
            "selection_key": "Humidity",
            "selected_model": hum_res["selected_model"],
            "registry_model": f"{hum_res['registry_model']} v{hum_res['registry_version']}",
            "status": hum_res["selection_status"],
            "validation_RMSE": hum_res["verification"]["validation_RMSE"],
            "test_RMSE": hum_res["verification"]["test_RMSE"],
            "explainability_method": "Exact Linear Contribution + Permutation Importance",
            "top_global_feature": hum_res["global_importance"][0]["feature"],
        },
        {
            "brief_metric": "Precipitation (Rain Probability)",
            "selection_key": "Rain probability",
            "selected_model": rain_res["selected_model"],
            "registry_model": f"{rain_res['registry_model']} v{rain_res['registry_version']}",
            "status": rain_res["selection_status"],
            "validation_RMSE": rain_res["selection_reconciliation"]["validation_RMSE"],
            "test_RMSE": rain_res["verification"]["test_RMSE"],
            "explainability_method": "Saabas Tree-Path Attribution (not TreeSHAP) + PR-AUC Permutation",
            "top_global_feature": rain_res["global_importance"][0]["feature"],
        },
        {
            "brief_metric": "Wind (Direction)",
            "selection_key": "Wind direction",
            "selected_model": wd_res["selected_model"],
            "registry_model": f"{wd_res['registry_model']} v{wd_res['registry_version']}",
            "status": wd_res["selection_status"],
            "validation_RMSE": wd_res["verification"]["validation_vector_RMSE"],
            "test_RMSE": wd_res["verification"]["test_vector_RMSE"],
            "explainability_method": "TF Integrated Gradients (sin/cos) + Circular Angular Sensitivity",
            "top_global_feature": wd_res["global_importance"][0]["feature"],
        },
    ]
    for nm in ["Precipitation", "UV", "Wind speed"]:
        ne = naive_res[nm]
        prov_rows.append(
            {
                "brief_metric": nm,
                "selection_key": nm,
                "selected_model": "Naive (24h persistence)",
                "registry_model": f"None (comparison: {ne['registered_comparison_model_not_selected']})",
                "status": ne["selection_status"],
                "validation_RMSE": ne["verification"]["validation_RMSE"],
                "test_RMSE": ne["verification"]["test_RMSE"],
                "explainability_method": "Exact Analytical Identity (100% lag-0 observation)",
                "top_global_feature": ne["feature_attribution"][0]["feature"],
            }
        )
    pd.DataFrame(prov_rows).to_csv(TABLES_DIR / "model_provenance_summary.csv", index=False)

    # Naive transparency table
    naive_rows = []
    for nm, ne in naive_res.items():
        naive_rows.append(
            {
                "metric": nm,
                "selected_model": ne["selected_model"],
                "formula": ne["formula"],
                "status": ne["selection_status"],
                "validation_RMSE": ne["verification"]["validation_RMSE"],
                "test_RMSE": ne["verification"]["test_RMSE"],
                "latest_observed": ne["latest_phase4_live_forecast"]["current_observed_value"],
                "latest_forecast": ne["latest_phase4_live_forecast"]["forecast_value"],
                "phase4_unit": ne["latest_phase4_live_forecast"]["phase4_reported_unit"],
                "comparison_model_not_selected": ne["registered_comparison_model_not_selected"],
            }
        )
    pd.DataFrame(naive_rows).to_csv(TABLES_DIR / "naive_baseline_transparency.csv", index=False)

    # Latest Phase 4 local attributions table (top 5 per ML metric)
    latest_rows = []
    for m_key, items, val_key, method_lbl in [
        ("AQI", aqi_res["local_explanations"][0]["contributions_by_feature"][:5], "net_ig_contribution_24h", "Integrated Gradients (24h net, US AQI)"),
        ("Temperature", temp_res["local_explanations"][0]["contributions"][:5], "contribution", "Exact Linear Contribution (°C)"),
        ("Humidity", hum_res["local_explanations"][0]["contributions"][:5], "contribution", "Exact Linear Contribution (%)"),
        ("Rain probability", rain_res["local_explanations"][0]["contributions"][:5], "tree_path_contribution", "Saabas Tree-Path (prob, not TreeSHAP)"),
        ("Wind direction", wd_res["local_explanations"][0]["contributions_by_feature"][:5], "vector_ig_magnitude_24h", "Integrated Gradients Vector Magnitude"),
    ]:
        for rank, it in enumerate(items, start=1):
            latest_rows.append(
                {
                    "metric": m_key,
                    "rank": rank,
                    "feature": it["feature"],
                    "label": it["label"],
                    "attribution_value": it[val_key],
                    "method": method_lbl,
                }
            )
    pd.DataFrame(latest_rows).to_csv(TABLES_DIR / "local_explanations_latest_phase4.csv", index=False)

    # Save master JSON (strip raw 24x19 nested heatmap arrays out? Keep them — small ~3KB — very useful for dashboard!)
    json_path = OUT_DIR / "explainability_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 4. Generate all 9 dashboard-ready plots
    print("Generating 9 dashboard-ready plots...", flush=True)
    plot_01_overview(summary)
    plot_02_aqi_lstm_global_temporal(aqi_res)
    plot_03_aqi_lstm_local(aqi_res)
    plot_04_sarimax_global(temp_res, hum_res)
    plot_05_sarimax_local(temp_res, hum_res)
    plot_06_rain_rf(rain_res)
    plot_07_wind_dir_global_temporal(wd_res)
    plot_08_wind_dir_local(wd_res)
    plot_09_naive_baselines(naive_res)

    elapsed = time.time() - t0
    print(f"\n=== Completed in {elapsed:.1f}s ===", flush=True)
    print(f"Summary JSON: {json_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Tables: {len(list(TABLES_DIR.glob('*.csv')))} CSV files", flush=True)
    print(f"Plots:  {len(list(PLOTS_DIR.glob('*.png')))} PNG files", flush=True)
    print("Live Phase 4 prediction parity (max abs diff):", {k: round(v, 6) for k, v in live_parity.items()}, flush=True)


if __name__ == "__main__":
    main()
