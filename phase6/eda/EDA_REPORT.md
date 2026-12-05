# AgentWeather Phase 6 — Exploratory Data Analysis (EDA) Report

**Location:** Karachi, Pakistan (`24.8607° N, 67.0011° E`, `Asia/Karachi` local timestamps)  
**Archive Span:** `2023-01-01 00:00:00` to `2025-12-31 23:00:00` (3 full calendar years, hourly resolution)  
**Source Script:** [run_eda.py](run_eda.py)  
**Machine-Readable Summary:** [eda_summary.json](eda_summary.json)

> **Methodological Safeguards:** All six existing CSV datasets were read strictly in read-only mode. No source dataset was altered or overwritten, no missing values were silently imputed, and no outliers were silently removed. Historical observations are analyzed separately from 24-hour-ahead target columns (`target_*_24h`), circular wind direction is analyzed with circular trigonometry ($\sin / \cos$ and polar wind roses), and feature correlation analysis is computed exclusively on the chronological training split (`multi_metric_training_data.csv`) to prevent test-set leakage.

---

## 1. Dataset Inventory, Dimensions, Types & Integrity Audit

| Dataset | Rows | Columns | Timestamp Range | Duplicate Rows / Timestamps | Missing Hourly Slots in Span | Total Missing Cells | Role (Observations vs. Targets) |
|---|---:|---:|---|---:|---:|---:|---|
| [historical_aqi.csv](../../historical_aqi.csv) | `26,304` | `4` | `2023-01-01 00:00` to `2025-12-31 23:00` | `0` / `0` | `0` | `0` | Raw hourly AQI observations (`us_aqi`, `pm2_5`, `pm10`) |
| [historical_weather.csv](../../historical_weather.csv) | `26,304` | `7` | `2023-01-01 00:00` to `2025-12-31 23:00` | `0` / `0` | `0` | `0` | Raw hourly weather observations (`temperature_2m`, `relative_humidity_2m`, `pressure_msl`, `wind_speed_10m`, `wind_direction_10m`, `precipitation`) |
| [historical_auxiliary_data.csv](../../historical_auxiliary_data.csv) | `26,304` | `3` | `2023-01-01 00:00` to `2025-12-31 23:00` | `0` / `0` | `0` | **`11,602`** | Raw hourly auxiliary observations (`uv_index`, `precipitation_probability`) |
| [historical_featured_data.csv](../../historical_featured_data.csv) | `26,112` | `30` | `2023-01-08 00:00` to `2025-12-30 23:00` | `0` / `0` | `0` | `0` | `28` observation/lag/rolling/cyclical features + `1` target (`target_aqi_24h`) |
| [multi_metric_training_data.csv](../../multi_metric_training_data.csv) | `20,865` | `21` | `2023-01-08 00:00` to `2025-05-26 08:00` | `0` / `0` | `0` | `0` | `12` observation/wind-vector features + `8` 24h-ahead targets (`target_*_24h`) |
| [multi_metric_testing_data.csv](../../multi_metric_testing_data.csv) | `5,223` | `21` | `2025-05-27 09:00` to `2025-12-30 23:00` | `0` / `0` | `0` | `0` | `12` observation/wind-vector features + `8` 24h-ahead targets (`target_*_24h`) |

### Key Structural & Timestamp Findings
- **Zero Duplicate Records & Strictly Monotonic Timestamps:** All six datasets have `0` duplicate full rows, `0` duplicate timestamps, `0` invalid timestamps, and strictly monotonic 1-hour increments with `0` internal hourly gaps.
- **Why `historical_featured_data.csv` Has `26,112` Rows (`192` Fewer Than `26,304`):** Dropping the first `168` hours (`2023-01-01 00:00` through `2023-01-07 23:00`) due to 168-hour AQI lag/rolling windows and the last `24` hours (`2025-12-31 00:00` through `2025-12-31 23:00`) because no 24-hour-ahead target exists yields `26,304 - 168 - 24 = 26,112` complete modeling rows.
- **Verified Chronological Split & 24-Hour Purge Gap (Zero Target Leakage):**
  - Training split ends at `2025-05-26 08:00:00` (`20,865` rows); testing split begins at `2025-05-27 09:00:00` (`5,223` rows).
  - Exact boundary delta is `25.0` hours (`24` purged hourly rows: `20,865 + 24 + 5,223 = 26,112`), with `0` overlapping timestamps. Because every target is shifted `+24` hours, no training row's 24-hour target overlaps with any test-set timestamp (`plots/10_train_test_split_integrity.png`).
- **Data Types Audit:** All timestamp columns are stored as CSV string (`object`) and parse cleanly to `datetime64[ns]`. Integer columns (`us_aqi`, `relative_humidity_2m`, `wind_direction_10m`, `hour`, `day_of_week`, `month`) are `int64`; continuous measurements, engineered lags/rolling means, cyclical encodings, and all `target_*_24h` columns are `float64`.

---

## 2. Missing-Value Analysis

- **Five of Six Datasets Are 100% Complete (`0` missing cells):** `historical_aqi.csv`, `historical_weather.csv`, `historical_featured_data.csv`, `multi_metric_training_data.csv`, and `multi_metric_testing_data.csv` contain zero missing values.
- **Single Column With Missing Data (`historical_auxiliary_data.csv::precipitation_probability`):**
  - **`11,602` missing values (`44.11%`)** out of `26,304` hourly records (`14,702` non-null records).
  - **Temporal Structure of Missingness (`plots/01_missing_values_overview.png` & `plots/06_timeseries_precip_uv_rainprob.png`):**
    - `11,534` consecutive leading hours (`2023-01-01 00:00:00` to `2024-04-25 13:00:00`) are `100%` null before the auxiliary archive begins recording `precipitation_probability` at `2024-04-25 14:00:00`.
    - `68` additional hours are null between `2024-04-25 14:00:00` and `2024-12-06 19:00:00`, after which the series is complete through `2025-12-31 23:00:00`.
  - **Modeling Implication:** Because `44.11%` of `precipitation_probability` is absent across 2023 and early 2024, Phase 3 correctly excluded raw `precipitation_probability` from the 3-year feature matrix and instead defined the complete binary rain occurrence target `target_rain_probability_24h = (precipitation.shift(-24) > 0.1).astype(float)`.

---

## 3. Descriptive Statistics & Outlier Analysis (Historical Raw Observations, `N = 26,304`)

### Outlier Methodology
Two explicit, reproducible statistical methods are evaluated on every non-circular numerical metric **without removing or altering any observations**:
1. **Tukey Interquartile Range (IQR) Rule:** Flags values below $Q_1 - 1.5 \times \text{IQR}$ or above $Q_3 + 1.5 \times \text{IQR}$.
2. **Modified Z-Score (Iglewicz & Hoaglin):** Flags values with $|M_i| = \left|0.6745 \cdot \frac{x_i - \text{median}}{\text{MAD}}\right| > 3.5$. When more than 50% of values equal `0.0` (so $\text{MAD} = 0$), Modified Z-score is mathematically undefined (`N/A`) and Tukey's unconditional $\text{IQR} = 0$ flags every non-zero observation; for those zero-inflated metrics, conditional non-zero statistics ($x > 0$) are also reported.

| Metric (Unit) | Valid `N` | Mean | Std | Min | Q25 | Median | Q75 | P95 | Max | Skew | Zero % | Tukey IQR Outliers (`%`) | Mod. Z (`>3.5`) Outliers (`%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **US AQI** (Index) | `26,304` | `90.92` | `28.80` | `47.0` | `71.0` | `83.0` | `102.0` | `153.0` | `297.0` | `+1.69` | `0.00%` | `1,697` (`6.45%`, all high `>148.5`) | `1,053` (`4.00%`) |
| **PM2.5** (µg/m³) | `26,304` | `29.54` | `17.48` | `3.8` | `19.0` | `24.9` | `34.6` | `60.5` | `339.0` | `+3.41` | `0.00%` | `1,519` (`5.77%`, all high `>58.0`) | `1,263` (`4.80%`) |
| **PM10** (µg/m³) | `26,304` | `63.61` | `38.48` | `3.9` | `39.8` | `54.5` | `76.1` | `131.8` | `497.3` | `+2.72` | `0.00%` | `1,359` (`5.17%`, all high `>130.55`) | `1,005` (`3.82%`) |
| **Temperature** (°C) | `26,304` | `26.51` | `4.86` | `8.9` | `23.7` | `27.4` | `29.8` | `33.2` | `41.6` | `-0.64` | `0.00%` | `372` (`1.41%`: `357` low `<14.55`, `15` high `>38.95`) | `112` (`0.43%`) |
| **Relative Humidity** (%) | `26,304` | `65.52` | `21.77` | `5.0` | `51.0` | `70.0` | `83.0` | `93.0` | `100.0` | `-0.67` | `0.00%` | `0` (`0.00%`) | `0` (`0.00%`) |
| **Pressure MSL** (hPa) | `26,304` | `1008.79` | `6.82` | `991.0` | `1003.4` | `1009.0` | `1014.6` | `1018.7` | `1024.6` | `-0.18` | `0.00%` | `0` (`0.00%`) | `0` (`0.00%`) |
| **Wind Speed** (km/h) | `26,304` | `14.78` | `7.21` | `0.0` | `9.3` | `13.6` | `19.4` | `28.2` | `46.6` | `+0.64` | `0.004%` | `189` (`0.72%`, all high `>34.55`) | `51` (`0.19%`) |
| **Precipitation** (mm) | `26,304` | `0.0274` | `0.3308` | `0.0` | `0.0` | `0.0` | `0.0` | `0.1` | `16.5` | `+26.62` | `93.66%` | `1,669` (`6.35%`, `IQR=0` flags all `>0`; `262` `>0.35 mm` among wet hours) | `N/A` (`MAD=0`) |
| **UV Index** (Index) | `26,304` | `1.71` | `2.37` | `0.0` | `0.0` | `0.05` | `3.35` | `6.75` | `7.85` | `+1.12` | `49.16%` | `0` (`0.00%`; `0` among `>0` daytime hours) | `11,803` (`44.87%`; observed `MAD = 0.05` non-zero, unreliable as anomaly count due to mixed day/night distribution) |
| **Precip. Probability** (%) | `14,702` | `4.46` | `15.15` | `0.0` | `0.0` | `0.0` | `0.0` | `31.95` | `100.0` | `+4.37` | `80.53%` | `2,862` (`19.47%`, `IQR=0` flags all `>0`; `227` `>78%` among `>0` hours) | `N/A` (`MAD=0`) |

> **Important Unit Note on `wind_speed_10m`:** Open-Meteo's historical archive returns `wind_speed_10m` in **km/h** (mean `14.78 km/h`, max `46.6 km/h`, matching `historical_weather.csv` and `multi_metric_training_data.csv`).

---

## 4. Circular Wind Direction Analysis (`wind_direction_10m`)

Because `wind_direction_10m` spans `1°` to `360°` where `1°` and `360°` are separated by `1°` rather than `359°`, linear mean/variance and linear boxplots are inappropriate. Using circular trigonometry ($\bar{\theta} = \operatorname{atan2}(\overline{\sin\theta}, \overline{\cos\theta}) \bmod 360^\circ$, mean resultant length $\bar{R} = \sqrt{\overline{\sin\theta}^2 + \overline{\cos\theta}^2}$, and circular standard deviation $s_0 = \sqrt{-2\ln \bar{R}}$; see `plots/08_wind_direction_circular_rose.png`):

| Regime (`2023–2025`) | Valid Hours | Circular Mean Direction | Mean Resultant Length ($\bar{R}$) | Circular Std Dev | Dominant Compass Sectors |
|---|---:|---:|---:|---:|---|
| **All Seasons** | `26,304` | `271.4°` (W) | `0.5119` | `66.3°` | `W` (`38.2%`), `SW` (`24.4%`), `NE` (`12.5%`), `NW` (`9.8%`) |
| **Winter (Nov–Feb)** | `8,664` | `357.6°` (N) | `0.3597` | `81.9°` | Bimodal: `NE` (`32.8%`) & `N` (`16.2%`) continental flow vs. `W` (`18.4%`) & `NW` (`10.8%`) |
| **Summer / Monsoon (May–Sep)** | `11,016` | `250.1°` (WSW) | `0.8534` | `32.3°` | Highly concentrated Arabian Sea breeze: `W` (`49.7%`) + `SW` (`38.3%`) = **`88.0%`** |

---

## 5. Short, Factual Per-Metric Observations

1. **US AQI (`us_aqi`):** Right-skewed (`skew = +1.69`, median `83`, mean `90.9`, max `297`, never below `47`). Monthly means peak in winter (`121.7` in Jan, `110.9` in Nov, `106.0` in Dec) and are lowest during May–Sep (`71.3–86.3`). Upper-tail IQR values (`6.45%` above `148.5`) reflect episodic winter pollution spikes rather than sensor corruption and must be retained for hazard forecasting.
2. **PM2.5 (`pm2_5`):** Strongly right-skewed (`skew = +3.41`, median `24.9 µg/m³`, P95 `60.5 µg/m³`, max `339.0 µg/m³`). Tracks US AQI seasonality closely (Jan mean `45.5 µg/m³` vs. May mean `20.0 µg/m³`).
3. **PM10 (`pm10`):** Strongly right-skewed (`skew = +2.72`, median `54.5 µg/m³`, max `497.3 µg/m³`). Unlike PM2.5, PM10 exhibits its highest monthly mean in **July** (`94.4 µg/m³`) alongside winter elevated levels (`68.4 µg/m³` in Jan), consistent with coarse mineral dust events in summer.
4. **Temperature (`temperature_2m`):** Mildly left-skewed (`skew = -0.64`, mean `26.51 °C`, median `27.40 °C`, range `8.9–41.6 °C`). Smooth annual cycle from cool winter (`19.2 °C` Jan mean) to warm pre-monsoon/summer (`30.6 °C` Jun mean, `30.5 °C` Jul mean). Only `1.41%` fall outside Tukey fences (`357` cold winter nights `< 14.55 °C`, `15` heatwave hours `> 38.95 °C`).
5. **Relative Humidity (`relative_humidity_2m`):** Mildly left-skewed (`skew = -0.67`, mean `65.5%`, median `70.0%`, range `5–100%`, `0` outliers). Higher during monsoon coastal inflow (Aug mean `80.9%`, Sep `78.7%`) and drier in winter (Dec mean `43.8%`, Jan `49.3%`).
6. **Atmospheric Pressure (`pressure_msl`):** Nearly symmetric (`skew = -0.18`, mean `1008.8 hPa`, range `991.0–1024.6 hPa`, `0` outliers). Exhibits a clean, strong inverse seasonal cycle: winter high (`1017.1 hPa` Jan mean) to summer monsoon low (`998.7 hPa` Jul mean).
7. **Wind Speed (`wind_speed_10m`):** Moderately right-skewed (`skew = +0.64`, mean `14.78 km/h`, median `13.6 km/h`, max `46.6 km/h`). Strong seasonal and diurnal structure: peaks in summer/monsoon afternoons (Aug mean `19.9 km/h`, Jun `19.8 km/h`) and weakens in winter (Dec mean `9.6 km/h`, Nov `9.9 km/h`). Only `0.72%` exceed the Tukey upper fence (`34.55 km/h`).
8. **Wind Direction (`wind_direction_10m`, `wind_direction_sin`, `wind_direction_cos`):** Strongly bimodal across seasons. Summer/monsoon winds are tightly locked onto W/SW (`88.0%`, $\bar{R} = 0.85$), while winter winds split between NE/N continental flow (`49.0%`) and W/NW sea breeze (`29.1%`, $\bar{R} = 0.36$). Representing wind direction as $(\sin\theta, \cos\theta)$ preserves $0^\circ/360^\circ$ continuity.
9. **Precipitation (`precipitation`):** Severely zero-inflated and heavy-tailed (`93.66%` exact zeros, `skew = +26.62`, max `16.5 mm/h`). Only `1,669` hours (`6.35%`) record `> 0 mm`, and among wet hours the median is `0.1 mm` (`Q75 = 0.2 mm`, `P95 = 1.86 mm`). Over `92%` of 3-year total rainfall (`665.3 mm` out of `721.6 mm`) occurs in **June–September**, peaking in August (`301.4 mm`).
10. **UV Index (`uv_index`):** Zero-inflated by the day/night cycle (`49.16%` exact zeros at night; `0` Tukey IQR outliers). During daylight hours (`uv_index > 0`, `N = 13,374`), values are well-behaved (mean `3.36`, median `3.20`, max `7.85`, `0` conditional IQR outliers) with a sharp midday peak and seasonal maximum in May (`2.25` 24h mean) vs. December (`1.15`). Note that the observed MAD is `0.05` (not zero), so the global Modified Z-score is mathematically defined (`11,803` / `44.87%`), but this count is heavily influenced by the mixed day/night distribution (`49.16%` nighttime zeros pulling both the median and MAD to `0.05`) and should not be interpreted as a reliable anomaly count.
11. **Precipitation Probability (`precipitation_probability`) & Binary Rain Target (`target_rain_probability_24h`):**
    - Raw `precipitation_probability` in `historical_auxiliary_data.csv` is `44.11%` missing (`11,602` nulls). Among the `14,702` valid records, `80.53%` are `0%`, with a conditional non-zero median of `10%` and P95 of `91%`.
    - In the modeling splits, the 24-hour binary rain target (`target_rain_probability_24h`) is severely imbalanced and exhibits seasonal shift between the train and test windows: **`1.86%`** positive (`389 / 20,865`) in `multi_metric_training_data.csv` (`2023-01` to `2025-05`) versus **`4.98%`** positive (`260 / 5,223`) in `multi_metric_testing_data.csv` (`2025-05` to `2025-12`, which contains the 2025 monsoon season).

---

## 6. Feature Correlation Analysis (Training Split Observations Only)

To prevent test-set leakage, Pearson ($r$) and Spearman rank ($\rho$) correlations were computed strictly on the `20,865` observed feature rows of `multi_metric_training_data.csv` (`plots/09_correlation_heatmap.png`), excluding all `target_*_24h` columns and encoding wind direction via `wind_direction_sin` and `wind_direction_cos`. **Correlations measure statistical association only and do not establish causation.**

| Feature A | Feature B | Pearson $r$ | Spearman $\rho$ | Factual Association Note |
|---|---|---:|---:|---|
| `us_aqi` | `pm2_5` | `+0.7396` | `+0.7861` | Strong positive association (PM2.5 is a primary component of US AQI calculation). |
| `temperature_2m` | `pressure_msl` | `-0.6730` | `-0.6934` | Strong inverse seasonal co-movement (warm summer low pressure vs. cool winter high pressure). |
| `pm2_5` | `pm10` | `+0.6362` | `+0.6544` | Strong positive association between fine and coarse particulate concentrations. |
| `temperature_2m` | `wind_direction_cos` | `-0.6130` | `-0.5785` | Cooler periods co-occur with northerly component (`cos > 0`); warmer periods with southerly/SW flow (`cos < 0`). |
| `temperature_2m` | `uv_index` | `+0.5398` | `+0.5696` | Positive diurnal and seasonal co-movement during daytime/summer hours. |
| `pressure_msl` | `wind_speed_10m` | `-0.5286` | `-0.5374` | Higher wind speeds co-occur with lower summer monsoon pressure. |
| `pressure_msl` | `wind_direction_cos` | `+0.5190` | `+0.5198` | Higher winter pressure co-occurs with northerly wind component. |
| `relative_humidity_2m` | `uv_index` | `-0.4411` | `-0.5164` | Inverse diurnal co-movement (higher humidity at night when UV is `0`, lower humidity near midday UV peak). |
| `us_aqi` | `pressure_msl` | `+0.4520` | `+0.5123` | Higher AQI co-occurs with winter high-pressure periods. |
| `us_aqi` | `wind_speed_10m` | `-0.2912` | `-0.3601` | Moderate negative rank association between wind speed and AQI levels. |
| `precipitation` | All other features | `|r| <= 0.10` | `|ρ| <= 0.24` | Weak linear/rank correlations due to `93.66%` zero-inflation, explaining why naive persistence and nonlinear/thresholded methods behave differently from linear regression on rain. |

---

## 7. Distinction Between Historical Observations and Target Columns

- **Observations (Features at time $t$):** Measured/archived conditions at timestamp $t$ (`us_aqi`, `pm2_5`, `pm10`, `temperature_2m`, `relative_humidity_2m`, `pressure_msl`, `wind_speed_10m`, `wind_direction_10m`, `precipitation`, `uv_index`, `precipitation_probability`).
- **24-Hour-Ahead Targets (Values at time $t + 24\text{h}$):**
  - `historical_featured_data.csv`: `target_aqi_24h` (`mean = 90.63`, `median = 82.0`, `std = 28.68`, `0` nulls).
  - `multi_metric_training_data.csv` & `multi_metric_testing_data.csv`: `target_temperature_24h`, `target_humidity_24h`, `target_precipitation_24h`, `target_uv_24h`, `target_wind_speed_24h`, `target_wind_direction_sin_24h`, `target_wind_direction_cos_24h`, and `target_rain_probability_24h`.
- Because `target_*_24h` columns represent future outcomes 24 hours ahead, they are excluded from feature-to-feature correlation matrices and analyzed separately in `eda_summary.json` (`target_columns_summary`) and `plots/10_train_test_split_integrity.png`.

---

## 8. Generated Plots Index (`phase6/eda/plots/`)

1. `01_missing_values_overview.png` — Dataset missing-cell audit and monthly missingness timeline for `precipitation_probability`.
2. `02_distributions_histograms.png` — Distribution histograms with mean/median markers for all 10 observed scalar metrics (log y-axis for zero-inflated precipitation metrics).
3. `03_boxplots_outliers.png` — Boxplots and Tukey `1.5×IQR` outlier summaries (with conditional `> 0` panels for `precipitation` and `precipitation_probability`).
4. `04_timeseries_air_quality.png` — 2023–2025 daily mean and 7-day rolling air-quality time series (`us_aqi`, `pm2_5`, `pm10`) with EPA AQI reference thresholds.
5. `05_timeseries_weather_core.png` — 2023–2025 daily mean and 7-day rolling core weather time series (`temperature_2m`, `relative_humidity_2m`, `pressure_msl`, `wind_speed_10m`).
6. `06_timeseries_precip_uv_rainprob.png` — Daily total precipitation, daily peak UV index, and auxiliary `precipitation_probability` (highlighting the missing 2023–Apr 2024 archive span).
7. `07_seasonal_diurnal_patterns.png` — Monthly seasonality and 24-hour diurnal cycles for AQI, PM2.5, Temperature, Humidity, Rain frequency, UV Index, and Wind Speed.
8. `08_wind_direction_circular_rose.png` — Circular polar wind roses (All Seasons, Winter Nov–Feb, Summer Monsoon May–Sep) with circular mean vectors and resultant lengths $\bar{R}$.
9. `09_correlation_heatmap.png` — Pearson and Spearman correlation heatmaps on training-split observations only (using `wind_direction_sin`/`cos`).
10. `10_train_test_split_integrity.png` — Chronological train/test split boundary, 24-hour purge gap verification, and 24-hour rain target class balance comparison.
