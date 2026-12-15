"""
AgentWeather Phase 6 — Exploratory Data Analysis (EDA)

Read-only exploratory data analysis script for Karachi historical weather,
air quality, auxiliary, feature-engineered, and chronological train/test
datasets.

Strict boundaries:
- Reads existing Phase 1-3 CSV datasets in read-only mode (never modifies them).
- Writes plots and an EDA summary to the selected output directory.
- Uses project-relative paths and requires no API keys or network access.
- Does not silently remove outliers or impute missing values.
- Handles circular wind direction with circular statistics (sin/cos & polar roses).
- Separates historical observations from 24-hour-ahead target columns and
  computes modeling correlation analysis on the training split only to avoid
  data leakage.
"""

from __future__ import annotations

import argparse
import json
import os
import site
import sys
from pathlib import Path
from typing import Any

# Ensure Matplotlib uses a writable temporary cache directory if ~/.config/matplotlib
# is read-only (e.g., restricted runners or sandboxes).
os.environ.setdefault("MPLCONFIGDIR", "/tmp/agentweather_mplconfig")

import numpy as np
import pandas as pd

try:
    import matplotlib
except ImportError:
    # Read-only fallback to existing user site-packages if matplotlib is installed
    # at user scope rather than inside the project virtualenv. Never installs packages.
    user_site = site.getusersitepackages()
    if user_site and Path(user_site).exists() and user_site not in sys.path:
        sys.path.append(user_site)
    try:
        import matplotlib
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to generate EDA plots but is not installed in "
            "this Python environment. Please install matplotlib after approval."
        ) from exc

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Project-relative paths (works from repository root or any working directory)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EDA_DIR = Path(__file__).resolve().parent
PLOTS_DIR = EDA_DIR / "plots"
SUMMARY_JSON_PATH = EDA_DIR / "eda_summary.json"

DATASET_FILES = [
    "historical_aqi.csv",
    "historical_weather.csv",
    "historical_auxiliary_data.csv",
    "historical_featured_data.csv",
    "multi_metric_training_data.csv",
    "multi_metric_testing_data.csv",
]

# Historical observed numeric metrics (strictly observations, not target_*_24h)
OBSERVED_METRICS_META: list[dict[str, str]] = [
    {"col": "us_aqi", "label": "US AQI", "unit": "Index", "source": "historical_aqi.csv"},
    {"col": "pm2_5", "label": "PM2.5", "unit": "µg/m³", "source": "historical_aqi.csv"},
    {"col": "pm10", "label": "PM10", "unit": "µg/m³", "source": "historical_aqi.csv"},
    {"col": "temperature_2m", "label": "Temperature (2m)", "unit": "°C", "source": "historical_weather.csv"},
    {"col": "relative_humidity_2m", "label": "Relative Humidity (2m)", "unit": "%", "source": "historical_weather.csv"},
    {"col": "pressure_msl", "label": "Atmospheric Pressure (MSL)", "unit": "hPa", "source": "historical_weather.csv"},
    {"col": "wind_speed_10m", "label": "Wind Speed (10m)", "unit": "km/h", "source": "historical_weather.csv"},
    {"col": "precipitation", "label": "Precipitation", "unit": "mm", "source": "historical_weather.csv"},
    {"col": "uv_index", "label": "UV Index", "unit": "Index", "source": "historical_auxiliary_data.csv"},
    {
        "col": "precipitation_probability",
        "label": "Precipitation Probability",
        "unit": "%",
        "source": "historical_auxiliary_data.csv",
    },
]

# Styling configuration (pure Matplotlib, clean academic/publication style)
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    }
)


def load_datasets(root: Path = PROJECT_ROOT) -> dict[str, pd.DataFrame]:
    """Load all six project CSV datasets in read-only mode."""
    datasets: dict[str, pd.DataFrame] = {}
    for fname in DATASET_FILES:
        fpath = root / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required dataset not found: {fpath}")
        datasets[fname] = pd.read_csv(fpath)
    return datasets


def inspect_dataset_quality(name: str, df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute dimensions, dtypes, missing values, duplicate rows/timestamps,
    monotonicity, and hourly timestamp continuity for a dataset.
    """
    null_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    null_pcts = {
        col: round(float(cnt) / len(df) * 100.0, 4) if len(df) > 0 else 0.0
        for col, cnt in null_counts.items()
    }

    target_cols = [c for c in df.columns if c.startswith("target_")]
    feature_obs_cols = [
        c for c in df.columns if c != "timestamp" and not c.startswith("target_")
    ]

    ts_info: dict[str, Any] = {}
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        invalid_ts = int(ts.isna().sum())
        valid_ts = ts.dropna().reset_index(drop=True)
        dup_ts = int(valid_ts.duplicated().sum())
        is_monotonic = bool(valid_ts.is_monotonic_increasing)
        diffs = valid_ts.diff()
        expected_step = pd.Timedelta(hours=1)
        gap_mask = diffs.notna() & (diffs != expected_step)
        non_hourly_gaps = int(gap_mask.sum())
        gap_details: list[dict[str, Any]] = []
        if non_hourly_gaps > 0:
            gap_positions = np.flatnonzero(gap_mask.to_numpy())[:10]
            for pos in gap_positions:
                gap_details.append(
                    {
                        "prev_timestamp": str(valid_ts.iloc[pos - 1]),
                        "next_timestamp": str(valid_ts.iloc[pos]),
                        "gap_hours": round(float(diffs.iloc[pos].total_seconds() / 3600.0), 2),
                    }
                )
        expected_range_count = (
            int(((valid_ts.max() - valid_ts.min()).total_seconds() // 3600) + 1)
            if len(valid_ts) > 0
            else 0
        )
        ts_info = {
            "start": str(valid_ts.min()) if len(valid_ts) > 0 else None,
            "end": str(valid_ts.max()) if len(valid_ts) > 0 else None,
            "invalid_timestamps": invalid_ts,
            "duplicate_timestamps": dup_ts,
            "is_monotonic_increasing": is_monotonic,
            "expected_continuous_hourly_rows": expected_range_count,
            "missing_hourly_slots_in_span": int(expected_range_count - len(valid_ts)),
            "non_hourly_step_count": non_hourly_gaps,
            "sample_gaps": gap_details,
        }

    return {
        "dataset": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "observation_and_feature_columns": feature_obs_cols,
        "target_columns": target_cols,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "duplicate_full_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isna().sum().sum()),
        "missing_by_column_count": null_counts,
        "missing_by_column_pct": null_pcts,
        "timestamp_audit": ts_info,
    }


def compute_descriptive_and_outlier_stats(series: pd.Series) -> dict[str, Any]:
    """
    Compute descriptive statistics and outlier counts using two documented methods:
    1. Tukey IQR rule: values < Q1 - 1.5*IQR or > Q3 + 1.5*IQR.
    2. Modified Z-score (Iglewicz & Hoaglin): |0.6745 * (x - median) / MAD| > 3.5
       (reported as not applicable when MAD == 0 due to >50% constant/zero values).
    Never mutates or drops outliers.
    """
    total_n = int(len(series))
    missing_n = int(series.isna().sum())
    s = pd.to_numeric(series, errors="coerce").dropna()
    valid_n = int(len(s))
    if valid_n == 0:
        return {"count": 0, "missing": missing_n}

    q01, q05, q25, q50, q75, q95, q99 = np.quantile(
        s.to_numpy(dtype=float), [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    )
    iqr = float(q75 - q25)
    lower_fence = float(q25 - 1.5 * iqr)
    upper_fence = float(q75 + 1.5 * iqr)

    iqr_low_count = int((s < lower_fence).sum())
    iqr_high_count = int((s > upper_fence).sum())
    iqr_total_count = iqr_low_count + iqr_high_count

    mad = float(np.median(np.abs(s.to_numpy(dtype=float) - q50)))
    if mad > 0.0:
        mod_z = 0.6745 * (s.to_numpy(dtype=float) - q50) / mad
        mod_z_outliers = int((np.abs(mod_z) > 3.5).sum())
        mod_z_pct = round(mod_z_outliers / valid_n * 100.0, 4)
        mod_z_applicable = True
    else:
        mod_z_outliers = None
        mod_z_pct = None
        mod_z_applicable = False

    zero_count = int((s == 0.0).sum())
    nonzero = s[s > 0.0]
    nonzero_stats: dict[str, Any] | None = None
    if zero_count > 0 and len(nonzero) > 0:
        nz_q25, nz_q50, nz_q75, nz_q95 = np.quantile(
            nonzero.to_numpy(dtype=float), [0.25, 0.50, 0.75, 0.95]
        )
        nz_iqr = float(nz_q75 - nz_q25)
        nz_upper = float(nz_q75 + 1.5 * nz_iqr)
        nonzero_stats = {
            "nonzero_count": int(len(nonzero)),
            "nonzero_pct": round(len(nonzero) / valid_n * 100.0, 4),
            "nonzero_mean": round(float(nonzero.mean()), 4),
            "nonzero_median": round(float(nz_q50), 4),
            "nonzero_q25": round(float(nz_q25), 4),
            "nonzero_q75": round(float(nz_q75), 4),
            "nonzero_q95": round(float(nz_q95), 4),
            "nonzero_iqr": round(nz_iqr, 4),
            "nonzero_iqr_upper_fence": round(nz_upper, 4),
            "nonzero_iqr_high_outliers": int((nonzero > nz_upper).sum()),
        }

    return {
        "total_rows": total_n,
        "valid_count": valid_n,
        "missing_count": missing_n,
        "missing_pct": round(missing_n / total_n * 100.0, 4),
        "mean": round(float(s.mean()), 4),
        "std": round(float(s.std(ddof=1)), 4),
        "min": round(float(s.min()), 4),
        "p01": round(float(q01), 4),
        "p05": round(float(q05), 4),
        "q25": round(float(q25), 4),
        "median": round(float(q50), 4),
        "q75": round(float(q75), 4),
        "p95": round(float(q95), 4),
        "p99": round(float(q99), 4),
        "max": round(float(s.max()), 4),
        "skewness": round(float(s.skew()), 4),
        "kurtosis": round(float(s.kurtosis()), 4),
        "zero_count": zero_count,
        "zero_pct": round(zero_count / valid_n * 100.0, 4),
        "iqr": round(iqr, 4),
        "iqr_lower_fence": round(lower_fence, 4),
        "iqr_upper_fence": round(upper_fence, 4),
        "iqr_low_outliers": iqr_low_count,
        "iqr_high_outliers": iqr_high_count,
        "iqr_total_outliers": iqr_total_count,
        "iqr_outlier_pct": round(iqr_total_count / valid_n * 100.0, 4),
        "mad": round(mad, 4),
        "modified_z_applicable": mod_z_applicable,
        "modified_z_outliers_gt_3_5": mod_z_outliers,
        "modified_z_outlier_pct": mod_z_pct,
        "nonzero_conditional_stats": nonzero_stats,
    }


def compute_circular_wind_stats(deg_series: pd.Series) -> dict[str, Any]:
    """
    Compute circular statistics for wind direction in degrees (where 0° and 360°
    represent the same northerly direction).
    """
    s = pd.to_numeric(deg_series, errors="coerce").dropna()
    rad = np.deg2rad(s.to_numpy(dtype=float))
    mean_sin = float(np.mean(np.sin(rad)))
    mean_cos = float(np.mean(np.cos(rad)))
    mean_deg = float((np.rad2deg(np.arctan2(mean_sin, mean_cos)) + 360.0) % 360.0)
    r_bar = float(np.hypot(mean_sin, mean_cos))
    circ_std_rad = float(np.sqrt(max(0.0, -2.0 * np.log(max(r_bar, 1e-12)))))
    circ_std_deg = float(np.rad2deg(circ_std_rad))

    # 8-point compass sector shares
    sectors = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    sector_idx = (((s.to_numpy(dtype=float) % 360.0) + 22.5) // 45.0).astype(int) % 8
    sector_pct = {
        sectors[i]: round(float((sector_idx == i).mean() * 100.0), 2)
        for i in range(8)
    }

    return {
        "valid_count": int(len(s)),
        "missing_count": int(deg_series.isna().sum()),
        "min_recorded_deg": round(float(s.min()), 2),
        "max_recorded_deg": round(float(s.max()), 2),
        "mean_sin": round(mean_sin, 4),
        "mean_cos": round(mean_cos, 4),
        "circular_mean_deg": round(mean_deg, 2),
        "mean_resultant_length_R": round(r_bar, 4),
        "circular_std_rad": round(circ_std_rad, 4),
        "circular_std_deg": round(circ_std_deg, 2),
        "compass_sector_pct": sector_pct,
    }


def build_raw_historical_panel(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Assemble an in-memory read-only merged view of the three raw historical
    observation datasets (`historical_aqi.csv`, `historical_weather.csv`,
    `historical_auxiliary_data.csv`) aligned strictly by timestamp for EDA plots
    and summary checks. Does NOT write or modify any CSV.
    """
    aqi = datasets["historical_aqi.csv"].copy()
    weather = datasets["historical_weather.csv"].copy()
    aux = datasets["historical_auxiliary_data.csv"].copy()
    for df in (aqi, weather, aux):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    panel = (
        aqi.merge(weather, on="timestamp", how="outer", validate="one_to_one")
        .merge(aux, on="timestamp", how="outer", validate="one_to_one")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return panel


# ---------------------------------------------------------------------------
# Plot Generation Functions (saved strictly inside phase6/eda/plots/)
# ---------------------------------------------------------------------------

def plot_01_missing_values(
    datasets: dict[str, pd.DataFrame],
    quality_reports: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    aux = datasets["historical_auxiliary_data.csv"].copy()
    aux["timestamp"] = pd.to_datetime(aux["timestamp"])
    aux["year_month"] = aux["timestamp"].dt.to_period("M").astype(str)
    monthly_miss = (
        aux.groupby("year_month")["precipitation_probability"]
        .apply(lambda x: x.isna().mean() * 100.0)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left panel: Dataset-level missing cell count across all 6 datasets
    ds_names = list(quality_reports.keys())
    short_names = [n.replace(".csv", "") for n in ds_names]
    miss_counts = [quality_reports[n]["total_missing_cells"] for n in ds_names]
    colors = ["#dc2626" if c > 0 else "#16a34a" for c in miss_counts]
    bars = axes[0].barh(short_names, miss_counts, color=colors, alpha=0.88)
    axes[0].set_title("Total Missing Cells Across All Six Datasets")
    axes[0].set_xlabel("Missing Cell Count")
    axes[0].invert_yaxis()
    for bar, cnt in zip(bars, miss_counts):
        pct_note = ""
        if cnt > 0:
            pct_note = f" ({cnt / 26304 * 100:.1f}% of precip_prob)"
        axes[0].text(
            bar.get_width() + 180,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt:,}{pct_note}",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, max(miss_counts) * 1.60 if max(miss_counts) > 0 else 10)

    # Right panel: Monthly missingness % of precipitation_probability in historical_auxiliary_data.csv
    x_idx = np.arange(len(monthly_miss))
    axes[1].bar(x_idx, monthly_miss.to_numpy(), color="#ea580c", alpha=0.85, width=0.8)
    axes[1].set_title("Monthly Missingness: precipitation_probability (2023–2025)")
    axes[1].set_ylabel("Missing Values (%)")
    axes[1].set_xlabel("Month")
    axes[1].set_ylim(0, 108)
    tick_pos = x_idx[::3]
    axes[1].set_xticks(tick_pos)
    axes[1].set_xticklabels([monthly_miss.index[i] for i in tick_pos], rotation=45, ha="right")
    axes[1].axhline(100, color="#94a3b8", linestyle=":", linewidth=0.9)

    fig.suptitle(
        "AgentWeather Phase 6 EDA — Missing-Value Audit (No Silent Imputation Applied)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_02_distributions(panel: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(18, 8.0))
    axes_flat = axes.ravel()
    palette = [
        "#2563eb", "#7c3aed", "#9333ea", "#dc2626", "#0284c7",
        "#0d9488", "#059669", "#1d4ed8", "#d97706", "#ea580c",
    ]

    for ax, meta, color in zip(axes_flat, OBSERVED_METRICS_META, palette):
        col = meta["col"]
        s = pd.to_numeric(panel[col], errors="coerce").dropna()
        ax.hist(s, bins=40, color=color, alpha=0.78, edgecolor="white", linewidth=0.3)
        mean_v = float(s.mean())
        med_v = float(s.median())
        ax.axvline(mean_v, color="#111827", linestyle="--", linewidth=1.2, label=f"Mean: {mean_v:.2f}")
        ax.axvline(med_v, color="#facc15", linestyle="-", linewidth=1.4, label=f"Med: {med_v:.2f}")
        ax.set_title(f"{meta['label']} ({meta['unit']})", fontsize=9.5)
        ax.set_ylabel("Hours")
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.85)
        if col in ("precipitation", "precipitation_probability"):
            ax.set_yscale("log")
            ax.set_ylabel("Hours (log scale)")

    fig.suptitle(
        "Historical Observation Distributions (2023–2025 Raw Archive; Log Y-Scale for Zero-Inflated Precipitation Metrics)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_03_boxplots_outliers(
    panel: pd.DataFrame,
    metric_stats: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.8))
    axes_flat = axes.ravel()

    for ax, meta in zip(axes_flat, OBSERVED_METRICS_META):
        col = meta["col"]
        s = pd.to_numeric(panel[col], errors="coerce").dropna()
        st = metric_stats[col]

        if col in ("precipitation", "precipitation_probability"):
            nz = s[s > 0]
            bp = ax.boxplot(
                nz,
                vert=True,
                patch_artist=True,
                flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.35, "markerfacecolor": "#dc2626", "markeredgecolor": "none"},
                boxprops={"facecolor": "#fed7aa", "color": "#c2410c"},
                medianprops={"color": "#9a3412", "linewidth": 1.6},
            )
            ax.set_title(f"{meta['label']} (>0 Only)\nZero={st['zero_pct']:.1f}% | N(>0)={len(nz):,}", fontsize=8.8)
        else:
            bp = ax.boxplot(
                s,
                vert=True,
                patch_artist=True,
                flierprops={"marker": "o", "markersize": 2.2, "alpha": 0.3, "markerfacecolor": "#dc2626", "markeredgecolor": "none"},
                boxprops={"facecolor": "#bfdbfe", "color": "#1d4ed8"},
                medianprops={"color": "#1e3a8a", "linewidth": 1.6},
            )
            ax.set_title(
                f"{meta['label']} ({meta['unit']})\nIQR Outliers: {st['iqr_total_outliers']:,} ({st['iqr_outlier_pct']:.2f}%)",
                fontsize=8.8,
            )
        ax.set_xticks([])
        ax.set_ylabel(meta["unit"])

    fig.suptitle(
        "Boxplots & Tukey 1.5×IQR Outlier Overview (Zero-Inflated Precipitation Metrics Shown Conditioned on > 0)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_04_timeseries_air_quality(panel: pd.DataFrame, out_path: Path) -> None:
    daily = panel.set_index("timestamp")[["us_aqi", "pm2_5", "pm10"]].resample("D").mean()
    rolling7 = daily.rolling(7, min_periods=1).mean()

    fig, axes = plt.subplots(3, 1, figsize=(14, 8.8), sharex=True)
    specs = [
        ("us_aqi", "US AQI (Index)", "#1d4ed8"),
        ("pm2_5", "PM2.5 (µg/m³)", "#7c3aed"),
        ("pm10", "PM10 (µg/m³)", "#9333ea"),
    ]
    for ax, (col, ylabel, color) in zip(axes, specs):
        ax.plot(daily.index, daily[col], color=color, alpha=0.35, linewidth=0.8, label="Daily Mean")
        ax.plot(rolling7.index, rolling7[col], color=color, linewidth=1.6, label="7-Day Rolling Mean")
        if col == "us_aqi":
            ax.axhline(101, color="#f59e0b", linestyle="--", linewidth=1.0, label="EPA USG (101)")
            ax.axhline(151, color="#dc2626", linestyle="--", linewidth=1.0, label="EPA Unhealthy (151)")
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", fontsize=8.5, ncol=2)

    axes[0].set_title("Karachi Air Quality Time Series (2023–2025 Historical Observations)")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_05_timeseries_weather_core(panel: pd.DataFrame, out_path: Path) -> None:
    cols = ["temperature_2m", "relative_humidity_2m", "pressure_msl", "wind_speed_10m"]
    daily = panel.set_index("timestamp")[cols].resample("D").mean()
    rolling7 = daily.rolling(7, min_periods=1).mean()

    fig, axes = plt.subplots(4, 1, figsize=(14, 10.2), sharex=True)
    specs = [
        ("temperature_2m", "Temperature (°C)", "#dc2626"),
        ("relative_humidity_2m", "Relative Humidity (%)", "#0284c7"),
        ("pressure_msl", "Pressure MSL (hPa)", "#0d9488"),
        ("wind_speed_10m", "Wind Speed (km/h)", "#059669"),
    ]
    for ax, (col, ylabel, color) in zip(axes, specs):
        ax.plot(daily.index, daily[col], color=color, alpha=0.35, linewidth=0.8, label="Daily Mean")
        ax.plot(rolling7.index, rolling7[col], color=color, linewidth=1.6, label="7-Day Rolling Mean")
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", fontsize=8.5)

    axes[0].set_title("Karachi Core Weather Time Series (2023–2025 Historical Observations)")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_06_timeseries_precip_uv_rainprob(panel: pd.DataFrame, out_path: Path) -> None:
    idx_panel = panel.set_index("timestamp")
    daily_precip = idx_panel["precipitation"].resample("D").sum()
    daily_uv_max = idx_panel["uv_index"].resample("D").max()
    daily_pp_mean = idx_panel["precipitation_probability"].resample("D").mean()

    fig, axes = plt.subplots(3, 1, figsize=(14, 8.8), sharex=True)

    axes[0].bar(daily_precip.index, daily_precip.to_numpy(), width=2.0, color="#1d4ed8", alpha=0.85, label="Daily Total Precipitation (mm)")
    axes[0].set_ylabel("Daily Precip (mm)")
    axes[0].set_title("Karachi Precipitation, Peak UV Index & Auxiliary Precipitation Probability (2023–2025)")
    axes[0].legend(loc="upper right", fontsize=8.5)

    axes[1].plot(daily_uv_max.index, daily_uv_max, color="#d97706", alpha=0.45, linewidth=0.9, label="Daily Max UV Index")
    axes[1].plot(daily_uv_max.index, daily_uv_max.rolling(7, min_periods=1).mean(), color="#b45309", linewidth=1.6, label="7-Day Rolling Mean of Daily Max")
    axes[1].set_ylabel("Daily Max UV")
    axes[1].legend(loc="upper right", fontsize=8.5)

    axes[2].plot(daily_pp_mean.index, daily_pp_mean, color="#ea580c", linewidth=1.2, label="Daily Mean Precip Probability (%) — Non-Null Only")
    axes[2].axvspan(
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2024-04-25 13:00:00"),
        color="#fecaca",
        alpha=0.45,
        label="Missing Archive Window (2023-01-01 to 2024-04-25)",
    )
    axes[2].set_ylabel("Precip Prob (%)")
    axes[2].set_xlabel("Date")
    axes[2].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_07_seasonal_diurnal_patterns(panel: pd.DataFrame, out_path: Path) -> None:
    df = panel.copy()
    df["month"] = df["timestamp"].dt.month
    df["hour"] = df["timestamp"].dt.hour

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2))
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    # Row 1: Monthly seasonality
    m_aqi = df.groupby("month")["us_aqi"].mean()
    m_pm25 = df.groupby("month")["pm2_5"].mean()
    axes[0, 0].plot(m_aqi.index, m_aqi, marker="o", color="#1d4ed8", label="US AQI")
    axes[0, 0].plot(m_pm25.index, m_pm25, marker="s", color="#7c3aed", label="PM2.5 (µg/m³)")
    axes[0, 0].set_title("Monthly Mean AQI & PM2.5")
    axes[0, 0].set_xticks(range(1, 13))
    axes[0, 0].set_xticklabels(month_labels, rotation=45)
    axes[0, 0].legend(fontsize=8)

    m_temp = df.groupby("month")["temperature_2m"].mean()
    m_hum = df.groupby("month")["relative_humidity_2m"].mean()
    ax_t = axes[0, 1]
    ax_h = ax_t.twinx()
    l1 = ax_t.plot(m_temp.index, m_temp, marker="o", color="#dc2626", label="Temp (°C)")
    l2 = ax_h.plot(m_hum.index, m_hum, marker="^", color="#0284c7", label="Humidity (%)")
    ax_t.set_title("Monthly Mean Temperature & Humidity")
    ax_t.set_xticks(range(1, 13))
    ax_t.set_xticklabels(month_labels, rotation=45)
    ax_t.set_ylabel("Temp (°C)", color="#dc2626")
    ax_h.set_ylabel("Humidity (%)", color="#0284c7")
    lines = l1 + l2
    ax_t.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left")

    m_rain_hrs = df.groupby("month")["precipitation"].apply(lambda x: (x > 0.1).mean() * 100.0)
    axes[0, 2].bar(m_rain_hrs.index, m_rain_hrs, color="#2563eb", alpha=0.85)
    axes[0, 2].set_title("Monthly Rain-Hour Frequency (Precip > 0.1 mm)")
    axes[0, 2].set_xticks(range(1, 13))
    axes[0, 2].set_xticklabels(month_labels, rotation=45)
    axes[0, 2].set_ylabel("Hours with Rain (%)")

    # Row 2: Diurnal (24-hour) patterns
    h_aqi = df.groupby("hour")["us_aqi"].mean()
    axes[1, 0].plot(h_aqi.index, h_aqi, marker="o", color="#1d4ed8")
    axes[1, 0].set_title("Diurnal Cycle: Mean US AQI (Karachi Local Hour)")
    axes[1, 0].set_xlabel("Hour of Day")
    axes[1, 0].set_ylabel("US AQI")
    axes[1, 0].set_xticks(range(0, 24, 3))

    h_temp = df.groupby("hour")["temperature_2m"].mean()
    h_uv = df.groupby("hour")["uv_index"].mean()
    ax_dt = axes[1, 1]
    ax_du = ax_dt.twinx()
    l3 = ax_dt.plot(h_temp.index, h_temp, marker="o", color="#dc2626", label="Temp (°C)")
    l4 = ax_du.plot(h_uv.index, h_uv, marker="s", color="#d97706", label="UV Index")
    ax_dt.set_title("Diurnal Cycle: Temperature & UV Index")
    ax_dt.set_xlabel("Hour of Day")
    ax_dt.set_xticks(range(0, 24, 3))
    ax_dt.set_ylabel("Temp (°C)", color="#dc2626")
    ax_du.set_ylabel("UV Index", color="#d97706")
    lines2 = l3 + l4
    ax_dt.legend(lines2, [l.get_label() for l in lines2], fontsize=8, loc="upper left")

    h_ws = df.groupby("hour")["wind_speed_10m"].mean()
    axes[1, 2].plot(h_ws.index, h_ws, marker="o", color="#059669")
    axes[1, 2].set_title("Diurnal Cycle: Mean Wind Speed (Sea-Breeze Peak)")
    axes[1, 2].set_xlabel("Hour of Day")
    axes[1, 2].set_ylabel("Wind Speed (km/h)")
    axes[1, 2].set_xticks(range(0, 24, 3))

    fig.suptitle(
        "Seasonal & Diurnal Patterns Across Karachi Historical Observations (2023–2025)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_08_wind_direction_circular_rose(panel: pd.DataFrame, out_path: Path) -> None:
    df = panel[["timestamp", "wind_direction_10m", "wind_speed_10m"]].dropna().copy()
    df["month"] = df["timestamp"].dt.month

    subsets = [
        ("All Seasons (2023–2025)", df, "#2563eb"),
        ("Winter / NE Continental (Nov–Feb)", df[df["month"].isin([11, 12, 1, 2])], "#7c3aed"),
        ("Summer Monsoon / SW Sea Breeze (May–Sep)", df[df["month"].isin([5, 6, 7, 8, 9])], "#059669"),
    ]

    fig = plt.figure(figsize=(15.5, 5.8))
    n_bins = 16
    bin_edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    width = 2.0 * np.pi / n_bins * 0.92

    for idx, (title, sub, color) in enumerate(subsets, start=1):
        ax = fig.add_subplot(1, 3, idx, projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        angles_rad = np.deg2rad(sub["wind_direction_10m"].to_numpy(dtype=float) % 360.0)
        counts, _ = np.histogram(angles_rad, bins=bin_edges)
        pct = counts / max(len(angles_rad), 1) * 100.0
        ax.bar(bin_centers, pct, width=width, color=color, alpha=0.78, edgecolor="white", linewidth=0.5)

        circ = compute_circular_wind_stats(sub["wind_direction_10m"])
        mean_rad = np.deg2rad(circ["circular_mean_deg"])
        ax.annotate(
            "",
            xy=(mean_rad, max(pct) * 0.92),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 2.0},
        )
        ax.set_title(
            f"{title}\nCirc. Mean={circ['circular_mean_deg']:.1f}°, R={circ['mean_resultant_length_R']:.2f}",
            fontsize=9.5,
            pad=12,
        )
        ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
        ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])

    fig.suptitle(
        "Circular Wind Direction Analysis — Polar Wind Roses (0°/360° Continuous; Red Arrow = Circular Mean)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_09_correlation_heatmap(
    train_df: pd.DataFrame,
    out_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Pearson and Spearman correlations strictly on the training split
    (`multi_metric_training_data.csv`) observed features (using wind_direction_sin
    and wind_direction_cos instead of raw degrees, and excluding target_*_24h
    columns) to prevent test-set leakage and circular-angle distortion.
    """
    corr_cols = [
        "us_aqi",
        "pm2_5",
        "pm10",
        "temperature_2m",
        "relative_humidity_2m",
        "pressure_msl",
        "wind_speed_10m",
        "wind_direction_sin",
        "wind_direction_cos",
        "precipitation",
        "uv_index",
    ]
    short_labels = [
        "US AQI", "PM2.5", "PM10", "Temp", "Humidity", "Pressure",
        "Wind Spd", "Wind Sin", "Wind Cos", "Precip", "UV",
    ]
    sub = train_df[corr_cols]
    pearson = sub.corr(method="pearson")
    spearman = sub.corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2))
    for ax, mat, title in [
        (axes[0], pearson, "Pearson Correlation (Training Split Observations Only)"),
        (axes[1], spearman, "Spearman Rank Correlation (Training Split Observations Only)"),
    ]:
        im = ax.imshow(mat.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.grid(False)
        ax.set_xticks(np.arange(len(short_labels)))
        ax.set_yticks(np.arange(len(short_labels)))
        ax.set_xticklabels(short_labels, rotation=45, ha="right")
        ax.set_yticklabels(short_labels)
        ax.set_title(title, fontsize=10.5)
        for i in range(len(short_labels)):
            for j in range(len(short_labels)):
                val = float(mat.iloc[i, j])
                txt_color = "white" if abs(val) >= 0.55 else "#111827"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Feature Correlations (No Test Leakage; Wind Direction Represented as Circular sin/cos; Association ≠ Causation)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return pearson, spearman


def plot_10_train_test_split_integrity(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    tr = train_df.copy()
    te = test_df.copy()
    tr["timestamp"] = pd.to_datetime(tr["timestamp"])
    te["timestamp"] = pd.to_datetime(te["timestamp"])

    purge_gap_hours = float(
        (te["timestamp"].min() - tr["timestamp"].max()).total_seconds() / 3600.0
    )
    purged_rows = int(round(purge_gap_hours)) - 1

    tr_daily = tr.set_index("timestamp")["temperature_2m"].resample("D").mean()
    te_daily = te.set_index("timestamp")["temperature_2m"].resample("D").mean()

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    # Left: Chronological timeline with 24-hour purge boundary
    axes[0].plot(tr_daily.index, tr_daily, color="#2563eb", linewidth=1.1, label=f"Train ({len(tr):,} hrs)")
    axes[0].plot(te_daily.index, te_daily, color="#ea580c", linewidth=1.1, label=f"Test ({len(te):,} hrs)")
    axes[0].axvline(tr["timestamp"].max(), color="#111827", linestyle="--", linewidth=1.2, label=f"Purge Gap ({purged_rows}h)")
    axes[0].set_title("Chronological Train/Test Split & 24-Hour Purge Boundary")
    axes[0].set_ylabel("Daily Mean Temperature (°C)")
    axes[0].set_xlabel("Date")
    axes[0].legend(fontsize=8.5)

    # Right: Binary 24h Rain Target Class Balance (Train vs Test)
    tr_rain_pct = float(tr["target_rain_probability_24h"].mean() * 100.0)
    te_rain_pct = float(te["target_rain_probability_24h"].mean() * 100.0)
    bars = axes[1].bar(
        ["Training Split\n(2023-01 to 2025-05)", "Testing Split\n(2025-05 to 2025-12)"],
        [tr_rain_pct, te_rain_pct],
        color=["#2563eb", "#ea580c"],
        alpha=0.85,
        width=0.5,
    )
    axes[1].set_title("24h-Ahead Rain Target Rate (target_rain_probability_24h == 1)")
    axes[1].set_ylabel("Positive Rain-Hour Target Share (%)")
    axes[1].set_ylim(0, max(tr_rain_pct, te_rain_pct) * 1.35)
    for bar, val, cnt, tot in zip(
        bars,
        [tr_rain_pct, te_rain_pct],
        [int(tr["target_rain_probability_24h"].sum()), int(te["target_rain_probability_24h"].sum())],
        [len(tr), len(te)],
    ):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.15,
            f"{val:.2f}%\n({cnt:,} / {tot:,})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle(
        "Modeling Split Integrity — Chronological Separation & Target Class Balance",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {
        "train_rows": int(len(tr)),
        "train_start": str(tr["timestamp"].min()),
        "train_end": str(tr["timestamp"].max()),
        "test_rows": int(len(te)),
        "test_start": str(te["timestamp"].min()),
        "test_end": str(te["timestamp"].max()),
        "boundary_delta_hours": purge_gap_hours,
        "purged_hourly_rows": purged_rows,
        "temporal_overlap_rows": int(len(set(tr["timestamp"]).intersection(set(te["timestamp"])))),
        "train_rain_target_positive_count": int(tr["target_rain_probability_24h"].sum()),
        "train_rain_target_positive_pct": round(tr_rain_pct, 4),
        "test_rain_target_positive_count": int(te["target_rain_probability_24h"].sum()),
        "test_rain_target_positive_pct": round(te_rain_pct, 4),
    }


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = load_datasets(PROJECT_ROOT)

    # 1. Dataset-level quality audit across all 6 CSV files
    quality_reports = {
        name: inspect_dataset_quality(name, df) for name, df in datasets.items()
    }

    # 2. Historical raw observation panel (2023-01-01 to 2025-12-31, 26,304 rows)
    raw_panel = build_raw_historical_panel(datasets)

    # 3. Descriptive & outlier statistics for all 10 observed scalar metrics
    observed_metric_stats = {
        meta["col"]: compute_descriptive_and_outlier_stats(raw_panel[meta["col"]])
        for meta in OBSERVED_METRICS_META
    }

    # 4. Circular wind direction statistics (overall + seasonal)
    raw_panel["month"] = raw_panel["timestamp"].dt.month
    wind_direction_stats = {
        "overall": compute_circular_wind_stats(raw_panel["wind_direction_10m"]),
        "winter_nov_feb": compute_circular_wind_stats(
            raw_panel.loc[raw_panel["month"].isin([11, 12, 1, 2]), "wind_direction_10m"]
        ),
        "monsoon_may_sep": compute_circular_wind_stats(
            raw_panel.loc[raw_panel["month"].isin([5, 6, 7, 8, 9]), "wind_direction_10m"]
        ),
    }

    # 5. Auxiliary precipitation_probability missingness temporal audit
    aux = datasets["historical_auxiliary_data.csv"].copy()
    aux["timestamp"] = pd.to_datetime(aux["timestamp"])
    pp_nonnull_ts = aux.loc[aux["precipitation_probability"].notna(), "timestamp"]
    pp_null_ts = aux.loc[aux["precipitation_probability"].isna(), "timestamp"]
    first_nonnull = pp_nonnull_ts.min()
    aux_missing_audit = {
        "total_rows": int(len(aux)),
        "non_null_rows": int(len(pp_nonnull_ts)),
        "null_rows": int(len(pp_null_ts)),
        "null_pct": round(len(pp_null_ts) / len(aux) * 100.0, 4),
        "first_non_null_timestamp": str(first_nonnull),
        "last_non_null_timestamp": str(pp_nonnull_ts.max()),
        "last_null_timestamp": str(pp_null_ts.max()),
        "leading_contiguous_null_rows": int((aux["timestamp"] < first_nonnull).sum()),
        "null_rows_after_first_non_null": int(
            aux.loc[aux["timestamp"] >= first_nonnull, "precipitation_probability"].isna().sum()
        ),
    }

    # 6. Training-split target column summary (strictly separated from observations)
    train_df = datasets["multi_metric_training_data.csv"]
    test_df = datasets["multi_metric_testing_data.csv"]
    featured_df = datasets["historical_featured_data.csv"]

    target_columns_summary: dict[str, Any] = {
        "historical_featured_data.csv::target_aqi_24h": compute_descriptive_and_outlier_stats(
            featured_df["target_aqi_24h"]
        )
    }
    for t_col in [c for c in train_df.columns if c.startswith("target_")]:
        target_columns_summary[f"multi_metric_training_data.csv::{t_col}"] = (
            compute_descriptive_and_outlier_stats(train_df[t_col])
        )

    # 7. Generate all 10 EDA plots inside phase6/eda/plots/
    plot_01_missing_values(datasets, quality_reports, PLOTS_DIR / "01_missing_values_overview.png")
    plot_02_distributions(raw_panel, PLOTS_DIR / "02_distributions_histograms.png")
    plot_03_boxplots_outliers(raw_panel, observed_metric_stats, PLOTS_DIR / "03_boxplots_outliers.png")
    plot_04_timeseries_air_quality(raw_panel, PLOTS_DIR / "04_timeseries_air_quality.png")
    plot_05_timeseries_weather_core(raw_panel, PLOTS_DIR / "05_timeseries_weather_core.png")
    plot_06_timeseries_precip_uv_rainprob(raw_panel, PLOTS_DIR / "06_timeseries_precip_uv_rainprob.png")
    plot_07_seasonal_diurnal_patterns(raw_panel, PLOTS_DIR / "07_seasonal_diurnal_patterns.png")
    plot_08_wind_direction_circular_rose(raw_panel, PLOTS_DIR / "08_wind_direction_circular_rose.png")
    pearson_corr, spearman_corr = plot_09_correlation_heatmap(
        train_df, PLOTS_DIR / "09_correlation_heatmap.png"
    )
    split_integrity = plot_10_train_test_split_integrity(
        train_df, test_df, PLOTS_DIR / "10_train_test_split_integrity.png"
    )

    # Extract top notable correlations (|r| >= 0.30, upper triangle only)
    top_correlations: list[dict[str, Any]] = []
    cols = list(pearson_corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pr = float(pearson_corr.iloc[i, j])
            sr = float(spearman_corr.iloc[i, j])
            if abs(pr) >= 0.30 or abs(sr) >= 0.30:
                top_correlations.append(
                    {
                        "feature_a": cols[i],
                        "feature_b": cols[j],
                        "pearson_r": round(pr, 4),
                        "spearman_rho": round(sr, 4),
                    }
                )
    top_correlations.sort(key=lambda d: max(abs(d["pearson_r"]), abs(d["spearman_rho"])), reverse=True)

    # Seasonal / diurnal summary tables for accurate reporting
    monthly_means = (
        raw_panel.groupby("month")[
            ["us_aqi", "pm2_5", "pm10", "temperature_2m", "relative_humidity_2m", "pressure_msl", "wind_speed_10m", "uv_index"]
        ]
        .mean()
        .round(3)
        .to_dict(orient="index")
    )
    monthly_precip_totals = (
        raw_panel.groupby("month")["precipitation"].sum().round(2).to_dict()
    )

    summary = {
        "datasets_quality": quality_reports,
        "observed_metrics_statistics": observed_metric_stats,
        "wind_direction_circular_statistics": wind_direction_stats,
        "auxiliary_precipitation_probability_missingness": aux_missing_audit,
        "train_test_split_integrity": split_integrity,
        "target_columns_summary": target_columns_summary,
        "notable_training_correlations_abs_ge_0_30": top_correlations,
        "monthly_means": {str(k): v for k, v in monthly_means.items()},
        "monthly_precip_total_mm_3yr": {str(k): float(v) for k, v in monthly_precip_totals.items()},
        "generated_plots": sorted(p.name for p in PLOTS_DIR.glob("*.png")),
    }

    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 72)
    print("AGENTWEATHER PHASE 6 EDA COMPLETED SUCCESSFULLY")
    print("=" * 72)
    print(f"Summary JSON: {SUMMARY_JSON_PATH}")
    print(f"Plots saved ({len(summary['generated_plots'])}): {PLOTS_DIR}/")
    for p_name in summary["generated_plots"]:
        print(f"  - {p_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit the historical AgentWeather data before training.")
    parser.add_argument("--output-dir", type=Path, default=EDA_DIR)
    args = parser.parse_args()
    PLOTS_DIR = args.output_dir / "plots"
    SUMMARY_JSON_PATH = args.output_dir / "eda_summary.json"
    main()
