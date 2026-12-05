# AgentWeather Phase 6 — Model Explainability Report

**Location:** Karachi, Pakistan (`24.8607° N, 67.0011° E`, `Asia/Karachi`)  
**Source Script:** [run_explainability.py](run_explainability.py)  
**Dashboard Payload:** [explainability_summary.json](explainability_summary.json)  
**Tables Directory:** `tables/` (`10` CSV files) | **Plots Directory:** `plots/` (`9` PNG files)

> **Attribution Is Not Causation:** Every attribution, permutation score, and gradient profile in this report measures **how each already-trained model's predictions respond to its input features** (statistical reliance / sensitivity). Because atmospheric and air-quality variables are strongly correlated (e.g., `us_aqi` with `pm2_5`, `temperature_2m` with `pressure_msl` and seasonal encodings), model attributions must not be interpreted as physical or meteorological causation.

> **Read-Only Guarantee & Dependencies:** All explanations were generated strictly read-only from existing Phase 1–5 model artifacts, scalers, and historical/live datasets with **zero retraining**, **zero artifact/preprocessing modification**, and **zero new package installations** (using installed `tensorflow==2.21.0`, `keras==3.12.4`, `scikit-learn==1.7.2`, `statsmodels==0.15.0`, `numpy`, `pandas`, and `matplotlib==3.10.9`). External `shap` and `lime` libraries are not installed in this environment.

---

## 1. Verified Model Provenance & Selection Reconciliation

All models were verified against [final_model_selection.json](../../multimetric_results/final_model_selection.json), [promotion_review.json](../../multimetric_results/promotion_review.json), [forecast_agent.py](../../phase4/forecast_agent.py), and [shared_state.json](../../phase4_storage/shared_state.json). Every local artifact matched its `registry_artifacts/` copy byte-for-byte by MD5 checksum, and reproduced the latest Phase 4 live forecasts (`2026-11-25 23:00 → 2026-11-26 23:00`) within rounding precision (`max |diff| <= 3.8e-5`).

| Brief Metric (6 Top-Level / 8 Sub-Targets) | Selected Model (Verified) | Artifact(s) & Registry Version | Selection Status | Validation RMSE | Holdout Test Score | Explainability Method Applied |
|---|---|---|---|---:|---:|---|
| **1. Air Quality Index (AQI)** | **LSTM** | [lstm_aqi_final.keras](../../lstm_aqi_final.keras) + scalers (`aqi_lstm v1`) | `EXISTING_CHAMPION` | `17.6329` | RMSE `14.3447`, $R^2$ `0.5543` | TensorFlow Integrated Gradients + Grouped Permutation Importance |
| **2. Temperature (°C)** | **SARIMAX** `order=(0,0,0)` | [temperature_sarimax.pkl](../../multimetric_models/temperature_sarimax.pkl) (`temperature_sarimax v2`) | `EXISTING_CHAMPION` | `1.1174` | RMSE `1.0390`, $R^2$ `0.9370` | Verified Exact Linear Contributions + Permutation Importance |
| **3a. Precipitation (mm)** | **Naive 24h Persistence** | Analytical identity $\hat{y}_{t+24}=\max(0, x_t)$ *(non-promoted comparison: `precipitation_sarimax v1`)* | `RETAIN_BASELINE` | `0.0038` | RMSE `0.8134` | Transparent Exact Identity Attribution (`100%` lag-0) |
| **3b. Rain Probability** | **Random Forest** *(probability winner)* | [rain_classifier_rf.pkl](../../multimetric_models/rain_classifier_rf.pkl) (`rain_probability_rf v1`) | `EXISTING_CHAMPION` | `0.2148` *(PR-AUC `0.2083`)* | PR-AUC `0.1506`, RMSE `0.2156` | Saabas Tree-Path Attribution *(NOT exact TreeSHAP)* + PR-AUC Permutation |
| **4. Humidity (%)** | **SARIMAX** `order=(0,0,0)` | [humidity_sarimax.pkl](../../multimetric_models/humidity_sarimax.pkl) (`humidity_sarimax v1`) | `EXISTING_CHAMPION` | `13.9065` | RMSE `10.2091`, $R^2$ `0.7791` | Verified Exact Linear Contributions + Permutation Importance |
| **5. UV Index** | **Naive 24h Persistence** | Analytical identity $\hat{y}_{t+24}=\max(0, x_t)$ *(non-promoted comparison: `uv_sarimax v1`)* | `RETAIN_BASELINE` | `0.1203` | RMSE `0.5899`, $R^2$ `0.9360` | Transparent Exact Identity Attribution (`100%` lag-0) |
| **6a. Wind Speed** | **Naive 24h Persistence** | Analytical identity $\hat{y}_{t+24}=\max(0, x_t)$ *(non-promoted comparison: `wind_speed_sarimax v1`)* | `RETAIN_BASELINE` | `3.4591` | RMSE `3.5277`, $R^2$ `0.4158` | Transparent Exact Identity Attribution (`100%` lag-0) |
| **6b. Wind Direction** | **Multi-Target LSTM** *(outputs 5 & 6: sin, cos)* | [weather_multimetric_lstm.keras](../../multimetric_models/weather_multimetric_lstm.keras) + [weather_lstm_preprocessing.pkl](../../multimetric_models/weather_lstm_preprocessing.pkl) (`weather_multimetric_lstm v1`) | `EXISTING_CHAMPION` | Vector `0.4228` | Circular MAE `28.50°`, Vector RMSE `0.4196` | TF Integrated Gradients (`sin` & `cos`) + Circular Angular Sensitivity |

### Rain Probability Selection Reconciliation
Before explaining [rain_classifier_rf.pkl](../../multimetric_models/rain_classifier_rf.pkl), we reconciled all four governance sources:
1. [final_model_selection.json](../../multimetric_results/final_model_selection.json) sets `"Rain probability": {"model": "Random Forest", "promotion_candidate": false, ...}`.
2. [promotion_review.json](../../multimetric_results/promotion_review.json) sets `"status": "EXISTING_CHAMPION"`, `"registry_model": "rain_probability_rf"`, `"registry_version": 1`, `"champion": "Random Forest (probability) / Naive persistence (binary F1)"`.
3. [rain_classifier_rf.pkl](../../multimetric_models/rain_classifier_rf.pkl) and `rain_classifier_rf_monsoon_candidate.pkl` have identical MD5 (`454f4827e759`). RF beats Naive on continuous probability RMSE (`0.2148` vs. `0.2718`) and PR-AUC (`0.2083` vs. `0.1304`). `promotion_candidate: false` solely reflects that the candidate monsoon threshold (`0.15`, validation F1 `0.3002`) improves over the incumbent threshold (`0.05`, F1 `0.2178`) but does not surpass Naive 24h binary persistence F1 (`0.3057`), so no v2 replacement was promoted.
4. [forecast_agent.py](../../phase4/forecast_agent.py) actively executes `rain_probability_rf v1` for production `Rain probability` forecasts.

**Conclusion:** Random Forest (`rain_probability_rf v1`) **is confirmed selected** for continuous rain probability forecasting and is therefore explained below, with the binary F1 comparison against Naive persistence documented transparently.

---

## 2. Numerical Verification & Completeness Checks

| Model | Verification Metric | Observed Value | Status |
|---|---|---:|---|
| **AQI LSTM** | Max diff vs. saved `lstm_test_predictions.csv` (`5,223` sequences) | `1.14e-05` US AQI | Exact match |
| **AQI LSTM** | Global IG (`N=250`, `m=50` trapezoidal) mean / max completeness error | `0.0311` / `0.1529` US AQI | Verified (`<0.2%` of baseline) |
| **Temperature SARIMAX** | Max `|get_forecast - linear_formula|` & test completeness error (`5,223` rows) | `7.11e-15` °C | Machine-precision exact |
| **Humidity SARIMAX** | Max `|get_forecast - linear_formula|` & test completeness error (`5,223` rows) | `1.42e-14` % (`0` clipped test rows) | Machine-precision exact |
| **Rain Probability RF** | Saabas tree-path max `|pred_diff|` & completeness error (`N=1,000`) | `1.11e-16` / `4.44e-16` prob | Machine-precision exact |
| **Rain Probability RF** | Test PR-AUC parity vs. `rain_classifier_monsoon_candidate.json` | `0.150595` (exact match) | Exact match |
| **Wind Direction LSTM** | Global IG (`N=200`, `m=50`) mean completeness err (`sin` / `cos`) | `0.0022` / `0.0016` | Verified (`<0.3%` of unit circle) |
| **All 5 ML Models** | Live Phase 4 `shared_state.json` prediction parity (`max |diff|`) | `0.0` to `3.8e-05` | Exact match |
| **All Output Files** | Recursive finiteness check (`NaN`/`Inf` audit across JSON & CSVs) | `0` non-finite values | Passed |

---

## 3. Metric-by-Metric Explainability Findings

### 3.1 Air Quality Index — AQI 24h LSTM (`aqi_lstm v1`)
- **Plots:** `plots/02_aqi_lstm_global_and_temporal.png`, `plots/03_aqi_lstm_local_explanations.png` | **Tables:** `tables/global_importance_aqi_lstm.csv`, `tables/lstm_temporal_lag_aqi.csv`
- **Global Feature Importance (`N=1,500` grouped trajectory permutation, 5 repeats; `N=250` IG):**
  1. **`pm2_5` (PM2.5)** is the dominant driver across both methods (`+10.73 ± 0.22` US AQI ΔRMSE when permuted; mean `|24h net IG| = 14.62` US AQI).
  2. **`aqi_rolling_mean_24h`** (`+1.56 ± 0.09` ΔRMSE; IG `3.73`), **`relative_humidity_2m`** (`+1.44 ± 0.08`; IG `3.27`), and **`temperature_2m`** (`+1.05 ± 0.10`; IG `2.77`) form the secondary meteorological/persistence tier.
  3. **`pm10`** (`+0.65` ΔRMSE; IG `5.38`) and **`us_aqi`** (`+0.51` ΔRMSE; IG `6.45`) exhibit larger IG than permutation ΔRMSE because `us_aqi`, `pm2_5`, `pm10`, and `aqi_rolling_mean_24h` are strongly collinear — permuting one alone allows the LSTM to partially compensate via correlated inputs.
  4. **`aqi_lag_24`** (`-0.09` ΔRMSE; IG `0.74`) contributes minimal incremental signal once the full 24-hour trajectory is present.
- **24-Hour Temporal Lag Attribution:** Importance increases smoothly toward the forecast origin (`t-0h`): the **most recent 6 hours (`t-5h` to `t-0h`) carry `36.37%`** of total stepwise `|IG|`, peaking at **`t-1h` (`6.90%`)** and **`t-2h` (`6.84%`)**, while the earliest 12 hours (`t-23h` to `t-12h`) contribute `34.25%`.
- **Representative Local Explanations (Baseline = `89.05` US AQI):**
  - *Test Peak AQI (`2025-11-01 23:00`, Pred `143.02`, Actual `151.0`):* Driven overwhelmingly by elevated `pm2_5` (`89.9 µg/m³`, IG `+84.03`) and `aqi_rolling_mean_24h` (`+16.07`), partially offset by `us_aqi` (`-27.58`) and `wind_speed_10m` (`-17.85`).
  - *Latest Phase 4 Live Forecast (`2026-11-25 23:00`, Pred `85.92`):* `wind_speed_10m` (`obs=3.77 m/s`, IG `-10.95`) and `us_aqi` (`-10.44`) pull the prediction down, offset by `pm10` (`+10.07`) and `pm2_5` (`+8.00`). *(See Section 4 on the `m/s` vs. `km/h` wind-speed scaling effect.)*

### 3.2 Temperature & Humidity — SARIMAX `order=(0,0,0)` (`temperature_sarimax v2`, `humidity_sarimax v1`)
- **Plots:** `plots/04_sarimax_temperature_humidity_global.png`, `plots/05_sarimax_local_waterfalls.png` | **Tables:** `tables/global_importance_temperature_sarimax.csv`, `tables/global_importance_humidity_sarimax.csv`
- **Mathematical Exactness:** Both artifacts have `order=(0,0,0)`, `seasonal_order=(0,0,0,0)`, `trend="c"` over 12 standardized exogenous features. Verified `max |get_forecast - linear_formula| <= 1.42e-14`, so every prediction decomposes exactly in physical units as $\hat{y}(x) = \phi_0 + \sum_{j=1}^{12} (\sigma_y \beta_j) z_j$, where $\phi_0$ equals the training mean (`26.36 °C` for Temperature; `65.56%` for Humidity).
- **Temperature Key Drivers:**
  - **`temperature_2m`** dominates (`+4.37 °C` per `+1 SD` / `+0.880 °C` per `+1 °C`; mean `|contrib| = 3.02 °C`; permutation ΔRMSE `+4.13 ± 0.03 °C`).
  - Seasonal/diurnal adjustments (`month_cos`: `-0.42 °C/SD`, `hour_sin`: `-0.26 °C/SD`), `relative_humidity_2m` (`+0.27 °C/SD`), and `uv_index` (`+0.27 °C/SD`) provide secondary refinement.
  - *Local Peak (`2025-09-29 14:00`, Pred `38.88 °C`, Actual `35.60 °C`):* `temperature_2m = 40.2 °C` (`z=+2.79`) contributes `+12.19 °C` above the `26.36 °C` baseline.
  - *Latest Phase 4 Live (`2026-11-25 23:00`, Pred `24.67 °C`):* `temperature_2m` (`-1.38 °C`) and November `month_cos` (`-0.53 °C`) pull below baseline, slightly offset by `wind_speed_10m` (`+0.32 °C` from `z=-1.60`).
- **Humidity Key Drivers:**
  - **`relative_humidity_2m`** dominates (`+13.69%` per `+1 SD`; mean `|contrib| = 11.49%`; permutation ΔRMSE `+12.27 ± 0.13%`), followed by seasonal/diurnal terms (`month_cos`: `-2.62%/SD`, `hour_sin`: `+2.23%/SD`, `hour_cos`: `+2.21%/SD`) and `uv_index` (`-1.94%/SD`).
  - *Local Peak (`2025-08-21 02:00`, Pred `99.91%`, Actual `98.0%`):* High observed humidity (`97%`, `+19.87%`) plus heavy rain (`12.8 mm`, `z=+57.6`, `+4.92%`) push the forecast to saturation.
  - *Latest Phase 4 Live (`2026-11-25 23:00`, Pred `64.57%`):* Winter seasonal `month_cos` (`-3.29%`) and observed humidity (`63%`, `-1.59%`) nearly cancel late-night `hour_cos` (`+3.02%`) and zero UV (`+1.40%`).

### 3.3 Rain Probability — Random Forest Classifier (`rain_probability_rf v1`)
- **Plot:** `plots/06_rain_rf_global_and_local.png` | **Table:** `tables/global_importance_rain_probability_rf.csv`
- **Method Labeling Note:** Local and global path decompositions use **Saabas tree-path attribution** across all `150` trees (`max completeness error = 4.44e-16`), which is **exact single-path additive decomposition and NOT exact coalition-averaged TreeSHAP**. Because the RF was trained with `class_weight="balanced_subsample"`, the root baseline probability across trees is `0.500` (not the raw `~1.86%` training prevalence).
- **Global Drivers (`N=5,223` test rows, `260` positive = `4.98%`):**
  - *By Test PR-AUC Permutation Importance (5 repeats):* **`wind_direction_cos`** (`+0.0326 ± 0.0031`), **`pressure_msl`** (`+0.0278 ± 0.0128`), **`precipitation`** (`+0.0162 ± 0.0025`), **`wind_direction_10m`** (`+0.0150 ± 0.0033`), and **`wind_direction_sin`** (`+0.0098 ± 0.0022`).
  - *By Mean `|Saabas Tree-Path Attribution|` (`N=1,000`) & Gini MDI:* **`pressure_msl`** ranks `#1` (`0.1067` prob; Gini `0.1622`), followed by `month_cos` (`0.0740`), `wind_speed_10m` (`0.0706`), `precipitation` (`0.0646`), and `month_sin` (`0.0524`). Together, low monsoon atmospheric pressure, coastal wind regime, seasonal phase, and active rain govern the model's rain probabilities.
- **Representative Local Tree-Path Explanations (Root Baseline = `0.500`):**
  - *Latest Phase 4 Live Forecast (`2026-11-25 23:00`, Pred `0.0065` / `0.65%`, well below both `0.05` and `0.15` thresholds):* High winter pressure (`1016 hPa`, `-0.1121`), November `month_cos` (`-0.1039`), cool temperature (`24.77 °C`, `-0.0829`), and dry conditions suppress probability to `<1%`.
  - *Highest-Probability Monsoon Rain Event (`2025-08-18 08:00`, Pred `0.5751` / `57.51%`, Actual `1`):* Low monsoon pressure (`1000.7 hPa`, `+0.1139`), `wind_direction_cos` (`+0.0740`), and August seasonality (`month_sin` `+0.0731`, `month_cos` `+0.0626`, `month` `+0.0510`) push probability well above both thresholds despite `0 mm` rain at forecast origin (`-0.0817`).

### 3.4 Wind Direction — Multi-Target LSTM (`weather_multimetric_lstm v1`, `sin` & `cos` Heads)
- **Plots:** `plots/07_wind_direction_lstm_global_and_temporal.png`, `plots/08_wind_direction_lstm_local_explanations.png` | **Tables:** `tables/global_importance_wind_direction_lstm.csv`, `tables/lstm_temporal_lag_wind_direction.csv`
- **Circular Angular Sensitivity (`N=1,200` grouped trajectory permutation, 5 repeats) & Global IG (`N=200`):**
  - **`wind_direction_cos`** produces the largest **accuracy degradation** when permuted (`+9.91° ± 0.44°` Δ Circular MAE; `+0.0835` Δ Vector RMSE; `17.73°` mean angular shift; IG vector magnitude `0.185`).
  - **`temperature_2m`** produces the largest **model sensitivity / angular shift** (`18.72° ± 0.42°` mean shift; `+2.37°` Δ Circular MAE; IG vector magnitude `0.288`, `sin` `0.206`, `cos` `0.171`), reflecting how the model strongly associates warm monsoon regimes with W/SW Arabian Sea flow and cool winter regimes with N/NE continental flow.
  - **`pressure_msl`** (`9.60°` shift), **`month_cos`** (`9.56°` shift), and **`uv_index`** (`8.22°` shift, `+2.08°` Δ Circular MAE) capture synoptic and diurnal sea-breeze transitions.
- **24-Hour Temporal Lag Attribution:** Even more recency-weighted than AQI — the **last 6 hours (`t-5h` to `t-0h`) carry `44.51%`** of total stepwise vector IG (peaking at **`t-2h` `7.96%`**, **`t-3h` `7.74%`**, **`t-1h` `7.72%`**), whereas the earliest 12 hours (`t-23h` to `t-12h`) contribute `25.61%`.
- **Representative Local Explanations (Baseline = `269.8° W`):**
  - *Summer Monsoon SW (`2025-08-02 13:00`, Pred `240.0° WSW`, Actual `235.0° SW`):* Low `pressure_msl` (`sin +0.077`, `cos -0.126`), `month_sin` (`sin -0.117`), and `wind_direction_cos` steer the baseline Westerly vector toward WSW/SW.
  - *Winter Continental NE (`2025-12-23 09:00`, Pred `45.0° NE`, Actual `48.0° NE`):* Cool winter `temperature_2m` (`sin +0.848`, `cos +0.477`) and December `month` (`sin +0.415`, `cos +0.132`) rotate the vector cleanly into the NE continental quadrant.
  - *Latest Phase 4 Live (`2026-11-25 23:00`, Pred `339.5° NNW`):* November `month` / `month_cos` push toward the northerly winter regime while `wind_speed_10m` (`3.77 m/s` unscaled) exerts the `#2` vector attribution (`cos -0.266`, `sin -0.116`).

### 3.5 Precipitation (mm), UV Index, and Wind Speed — Transparent Naive Persistence Baselines
- **Plot:** `plots/09_naive_persistence_baselines.png` | **Table:** `tables/naive_baseline_transparency.csv`
- All three metrics have `selection_status = RETAIN_BASELINE` because **no ML candidate beat Naive 24-hour persistence on validation RMSE**:
  - **Precipitation (mm):** Naive val RMSE `0.0038` vs. SARIMAX `0.0267`, LSTM `0.0310`, RF `0.0460`.
  - **UV Index:** Naive val RMSE `0.1203` ($R^2 = 0.9974$) vs. SARIMAX `0.1781`, RF `0.2293`, LSTM `0.4663`.
  - **Wind Speed:** Naive val RMSE `3.4591` vs. SARIMAX `4.0622`, RF `5.3522`, LSTM `5.4648`.
- **Exact Attribution:** $\hat{y}(t+24\text{h}) = \max(0, x(t))$ assigns **100.0% attribution to the single lag-0 observation $x(t)$** and **0.0% to all other features and earlier lags** (completeness error `0.0`). Registered comparison models (`precipitation_sarimax v1`, `uv_sarimax v1`, `wind_speed_sarimax v1`) are **not** used for selected forecasts.

---

## 4. Documented Limitations & Operational Diagnostics

1. **Wind-Speed Unit Inconsistency (Documented Without Modifying Phase 4):**
   - Historical Open-Meteo data ([multi_metric_testing_data.csv](../../multi_metric_testing_data.csv)) records `wind_speed_10m` in **km/h** (`min=0.60`, `median=10.80`, `mean=11.08`, `max=26.80`; 3-year mean `14.78 km/h`).
   - Live OpenWeatherMap data ([merged_data.csv](../../merged_data.csv)) records `wind_speed` in **m/s** (`min=0.74`, `median=3.80`, `mean=3.74`, `max=5.88` — roughly $3.6\times$ smaller).
   - [feature_adapter.py](../../phase4/feature_adapter.py) maps `"wind_speed" -> "wind_speed_10m"` directly without a `× 3.6` conversion. While the Naive Wind Speed forecast (`3.77 m/s`) is internally consistent with Phase 4's `"m/s"` label, all five ML models trained on Open-Meteo `km/h` receive live wind speeds ~`3.6×` below their training scale (`z = -1.60` SD at `3.77 m/s`). Local explanations clearly expose this distortion on the live snapshot (`-10.95` AQI in AQI LSTM, `+0.32 °C` in Temperature SARIMAX, and `#2` vector attribution in Wind Direction LSTM). **No Phase 4 files were modified in Phase 6; this is logged as an actionable finding for future maintenance.**
2. **Saabas Tree-Path Attribution vs. Exact TreeSHAP:** `shap` and `lime` are not installed in `venv`. Saabas tree-path attribution is exact and additive per prediction (`err <= 4.44e-16`), but can differ in feature ranking from coalition-averaged TreeSHAP when correlated splits appear at different tree depths (hence pairing it with PR-AUC permutation importance).
3. **Collinearity Attenuation in Permutation Importance:** Permuting a single correlated feature (e.g., `us_aqi` while `pm2_5` and `aqi_rolling_mean_24h` remain intact) understates total shared signal compared to gradient/path attributions; both perspectives are reported side-by-side.
4. **LSTM Numerical Integration Baseline & Residual:** Integrated Gradients uses the standardized zero tensor (training-set mean across all 24 lags) as its reference baseline with `m=50` (global) / `m=60` (local) trapezoidal steps, yielding small finite-integration residuals (`0.031` AQI; `0.002` sin/cos).
5. **Rain Probability Imbalance & Threshold Trade-off:** Positive test rain hours are `4.98%` (`260 / 5,223`). Probability calibration (`PR-AUC` / `RMSE`) favors RF, while binary thresholded F1 (`0.3002` at `0.15` vs. Naive `0.3057`) remains close — dashboards should present continuous rain probability alongside both thresholds (`0.15` monsoon-validated, `0.05` registered incumbent).

---

## 5. Dashboard-Ready Artifacts Index

### Plots (`plots/`)
1. `plots/01_model_selection_explainability_overview.png` — Verified provenance & explainability architecture across all 6 brief metrics (8 sub-targets).
2. `plots/02_aqi_lstm_global_and_temporal.png` — AQI LSTM grouped permutation importance, global IG, 24h lag × feature heatmap, and temporal lookback profile.
3. `plots/03_aqi_lstm_local_explanations.png` — AQI LSTM local IG explanations (Latest Phase 4 live forecast vs. peak winter AQI episode).
4. `plots/04_sarimax_temperature_humidity_global.png` — Temperature & Humidity SARIMAX exact standardized linear effects, mean `|contribution|`, and test permutation ΔRMSE.
5. `plots/05_sarimax_local_waterfalls.png` — Exact additive local linear contributions for Temperature & Humidity (live & peak test events).
6. `plots/06_rain_rf_global_and_local.png` — Rain Probability RF test PR-AUC permutation importance, global Saabas tree-path attribution, and local dry-live vs. peak-monsoon explanations.
7. `plots/07_wind_direction_lstm_global_and_temporal.png` — Wind Direction LSTM circular angular sensitivity (°), global `sin`/`cos` IG, and 24h temporal lag attribution.
8. `plots/08_wind_direction_lstm_local_explanations.png` — Wind Direction LSTM local `sin`/`cos` IG for Latest Live (`339.5° NNW`), Summer Monsoon (`240.0° WSW`), and Winter Continental (`45.0° NE`).
9. `plots/09_naive_persistence_baselines.png` — Validation RMSE justification and exact lag-0 persistence transparency for Precipitation, UV, and Wind Speed.

### Tables (`tables/`) & Master JSON
- [explainability_summary.json](explainability_summary.json) — Complete structured payload for the dashboard.
- `tables/model_provenance_summary.csv`, `tables/naive_baseline_transparency.csv`, `tables/local_explanations_latest_phase4.csv`
- `tables/global_importance_aqi_lstm.csv`, `tables/global_importance_temperature_sarimax.csv`, `tables/global_importance_humidity_sarimax.csv`, `tables/global_importance_rain_probability_rf.csv`, `tables/global_importance_wind_direction_lstm.csv`
- `tables/lstm_temporal_lag_aqi.csv`, `tables/lstm_temporal_lag_wind_direction.csv`
