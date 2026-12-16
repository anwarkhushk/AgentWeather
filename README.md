# AgentWeather — Final Project Report

**Automated 24-Hour Weather & Air-Quality Forecasting System with a LangGraph Agentic Reasoning Layer**

**Program:** 10Pearls SHINE — Data Science Internship
**Report Scope:** Complete project lifecycle, Phase 1 through Phase 6
**Forecast Location:** Karachi, Pakistan (`24.8607° N, 67.0011° E`, `Asia/Karachi`)
**Forecast Horizon:** 24 hours ahead (`T + 24h`)

---

## Project Description

AgentWeather is an end-to-end, automated forecasting system that predicts **six weather and air-quality metrics (eight modelled sub-targets)** for Karachi 24 hours into the future. The system schedules ingestion of live weather, air-quality and UV data hourly, maintains a three-year historical archive for supervised training, stores all features in a managed Feature Store, trains and compares statistical, classical machine-learning and deep-learning models under a strict chronological protocol, serves the selected champion models through a four-agent LangGraph reasoning layer, and exposes forecasts, explanations, agent telemetry and drift monitoring through a read-only Streamlit analytics dashboard. All ingestion, training, evaluation and agent execution is automated through GitHub Actions.

## Technologies Used

| Layer | Technology |
|---|---|
| Language / Runtime | Python 3.10 |
| Data Sources | OpenWeather Current Weather API; OpenWeather 5-day/3-hour Forecast API; Open-Meteo Air Quality API; Open-Meteo Forecast API (UV); Open-Meteo ERA5 Archive API; Open-Meteo Historical-Forecast API |
| Data Engineering | pandas 2.3.3, NumPy 2.2.6 |
| Feature Store & Model Registry | Hopsworks 5.2.3 (`hopsworks[python]`) |
| Statistical Modelling | statsmodels 0.15.0 (SARIMAX) |
| Classical ML | scikit-learn 1.7.2 (Random Forest regressor & classifier) |
| Deep Learning | TensorFlow 2.21.0 / Keras 3.12.4 (LSTM) |
| Scientific Computing | SciPy 1.15.3 (Kolmogorov–Smirnov drift test) |
| Agentic Orchestration | LangGraph 1.2.24, langchain-core 1.7.7 |
| LLM Provider | Groq Chat Completions API (`llama-3.3-70b-versatile`), with deterministic fallback |
| Automation / MLOps | GitHub Actions (scheduled, dispatchable and workflow-called pipelines) |
| Explainability | Integrated Gradients (TensorFlow), exact SARIMAX linear decomposition, Saabas tree-path attribution, permutation importance |
| Visualisation & Dashboard | Streamlit ≥ 1.49, Plotly ≥ 5.22, Matplotlib 3.10.9 |
| Testing | Python `unittest` (22 passing unit and integration tests in the follow-up audit) |

## Repository and Deployment

| Item | Value |
|---|---|
| GitHub repository URL | [AgentWeather GitHub repository](https://github.com/anwarkhushk/AgentWeather) |
| Public dashboard URL | [AgentWeather dashboard](https://agentweather.streamlit.app/) |
| Latest verified native hourly pipeline | [Scheduled hourly run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49880437319), 17 December 00:07 PKT |
| Drift-triggered retraining and validation gate | [Drift retraining validation artifact](https://github.com/anwarkhushk/AgentWeather/actions/runs/49880437319/artifacts/17041181679) · [Assigned drift issue #5](https://github.com/anwarkhushk/AgentWeather/issues/5) |
| Successful scheduled daily training | [Scheduled daily training](https://github.com/anwarkhushk/AgentWeather/actions/runs/49811347299), 16 December 18:46 PKT |
| Scheduled daily bulletin | [Scheduled bulletin and drift retraining](https://github.com/anwarkhushk/AgentWeather/actions/runs/49810656126), 16 December 18:42 PKT |
| Serving AQI explanation | [AQI v5 explanation](phase6/explainability/aqi_registry_explanation.json) · [Archived AQI v3 explanation](phase6/explainability/aqi_registry_explanation_v3.json) |
| Project brief and readiness audit | [Final submission checklist](SUBMISSION_CHECKLIST.md) |

> **Submission status as of 17 December 2026 PKT.** The forecasting, dashboard, scheduled bulletin and training, and live drift response passed. Sustained hourly execution remains the operational blocker. Hopsworks account-tier evidence remains open. [Final readiness checklist](SUBMISSION_CHECKLIST.md)

---

## Executive Summary

AgentWeather forecasts six weather and air-quality metrics for Karachi 24 hours ahead: **AQI, temperature, precipitation (split into precipitation amount in mm and rain probability), humidity, UV index, and wind (split into wind speed and wind direction)** — eight modelled sub-targets in total.

The system was built in six phases:

1. **Phase 1 — Feature pipeline.** Hourly ingestion of live AQI and UV data (Open-Meteo) and 3-hourly weather forecasts (OpenWeather), fused onto a common hourly timeline with explicit, bounded imputation, circular wind-direction interpolation, derived rate-of-change and rolling features, and upload to four Hopsworks Feature Groups.
2. **Phase 2 — Historical backfill and target generation.** A three-year (2023-01-01 → 2025-12-31) hourly observation archive of **26,304 records** retrieved from the Open-Meteo ERA5 archive and historical-forecast endpoints, expanded into lag/rolling/cyclical features and shifted by `-24` hours to create supervised 24-hour-ahead targets, then split chronologically into **20,865 training** and **5,223 testing** rows with a verified **24-hour purge gap** and zero timestamp overlap.
3. **Phase 3 — Model training and evaluation.** Four model families (Naive 24-hour persistence, Random Forest, SARIMAX, LSTM) were trained and compared per target on a time-ordered validation split, with the test split held out. Champions were selected **on validation only**. Five of the eight sub-targets are served by trained models (AQI → LSTM, temperature → SARIMAX, humidity → SARIMAX, rain probability → Random Forest, wind direction → multi-target LSTM); **three sub-targets (precipitation amount, UV index, wind speed) are served by Naive 24-hour persistence**, because no ML candidate beat the persistence baseline on validation RMSE.
4. **Phase 4 — LangGraph multi-agent system.** A `StateGraph` with four agents — Forecast, Alert, Drift and Weather Report — sharing a typed state object, backed by a persistent Forecast Ledger, Agent Call Log, Agent Failure Log and Drift Log, with a conditional edge that runs the Weather Report Agent only on daily runs or when new alerts fire.
5. **Phase 5 — Automation and MLOps.** GitHub Actions schedules hourly ingestion and daily training. A drift threshold breach requests extra training and an assigned GitHub issue. Training enables registry writes only for candidates that meet the same-family validation gate. The latest live run retained the serving models.
6. **Phase 6 — EDA, explainability and dashboard.** A ten-plot exploratory analysis of the full archive, a model-specific explainability suite (Integrated Gradients, exact SARIMAX linear decomposition, Saabas tree-path attribution, circular angular sensitivity, exact persistence attribution) with nine plots and ten tables, and a six-section read-only Streamlit monitoring dashboard.

**Final outcome.** The complete pipeline — ingestion, feature storage, training, selection, agentic serving, monitoring and analytics — is implemented and operational, with offline validation and test metrics recorded for every sub-target and operational agent telemetry recorded across eight local runs. The strongest results are on temperature (test RMSE `1.04 °C`, R² `0.937`) and UV index (test RMSE `0.59`, R² `0.936`); AQI forecasting reaches test R² `0.554` for the selected LSTM; wind speed and precipitation amount remain weak for every model family tested, and rain probability remains a low-precision minority-class problem. The system is deliberately honest about these outcomes: three sub-targets retain a persistence baseline rather than a trained model, and the report records each limitation explicitly rather than presenting the system as uniformly ML-driven.

---

## 1. Introduction and Project Objectives

### 1.1 Problem Statement

Karachi is a coastal megacity with two interacting hazard regimes. In winter, continental north-easterly flow combined with high atmospheric pressure traps particulate matter and drives air-quality episodes: the archive records monthly mean US AQI of `121.7` in January and a maximum of `297`. In summer, the south-west monsoon brings concentrated rainfall (`92%` of three-year total rainfall falls in June–September, peaking at `301.4 mm` in August), high humidity (August mean `80.9%`) and elevated heat. Residents, outdoor workers and people with respiratory or cardiovascular conditions need advance warning, but public forecasts rarely combine weather and air quality in one advisory, rarely give per-audience guidance, and rarely expose how a forecast was produced.

The technical problem is therefore: **produce, automatically and on a schedule, a 24-hour-ahead forecast of several weather and air-quality metrics for one city, translate those forecasts into audience-specific hazard advisories, and keep the whole chain auditable** — including which model produced each number, why, how good it has been measured to be, and whether the live data has drifted away from what the models were trained on.

### 1.2 Project Motivation

Three motivations shaped the design:

- **End-to-end rather than notebook-only.** The deliverable is a running system — scheduled ingestion, a managed Feature Store, a Model Registry, agents, automation and a dashboard — not a one-off model evaluation.
- **Honest model selection.** A forecasting system is only useful if its claims hold up. The project therefore adopted a strict protocol: chronological splits, a 24-hour purge gap, a Naive persistence baseline for every target, champion selection on validation only, and the willingness to **ship a baseline when the baseline wins**.
- **Auditability.** Every forecast is written to a ledger with its model name, version, family, selection status and validation score. Every LLM call is logged with its prompt, response, latency and status. Every drift check is logged with its statistic, threshold and outcome.

### 1.3 Objectives

1. Build an automated hourly ingestion and feature-engineering pipeline for weather, air-quality and UV data.
2. Backfill a multi-year hourly historical archive and derive supervised 24-hour-ahead targets with verifiable temporal integrity.
3. Store all raw and engineered features in the Hopsworks Feature Store and serve training directly from it.
4. Train and compare statistical, classical ML and deep-learning model families per target against a Naive persistence baseline, and select champions on validation metrics only.
5. Register model artifacts and metadata in the Hopsworks Model Registry.
6. Implement a LangGraph multi-agent reasoning layer for forecasting, hazard alerting, natural-language reporting and drift detection.
7. Automate ingestion, agent execution, training and promotion review with GitHub Actions.
8. Produce a full exploratory data analysis of the archive.
9. Produce model-appropriate explainability for every selected model, including the baselines.
10. Build a monitoring and analytics dashboard over the system's own artifacts and logs.

### 1.4 Scope

**In scope:** one city (Karachi); a single 24-hour-ahead point forecast per metric per run; six metrics / eight sub-targets; hourly ingestion and agent execution; daily training and promotion review; local and CI execution; a read-only dashboard.

**Out of scope:** multi-city forecasting; multi-horizon forecast curves (e.g. hourly out to 72 h); probabilistic/ensemble forecast intervals; automatic model promotion to production without human review; write-back of forecasts into user-facing channels (SMS, email, push).

### 1.5 The Six Forecast Metrics and Their Sub-Targets

The project brief defines six top-level metrics. Two of them decompose into two modelled sub-targets each, giving eight supervised targets:

| # | Brief Metric | Sub-Target(s) | Target Column(s) | Unit |
|---|---|---|---|---|
| 1 | Air Quality Index | AQI | `target_aqi_24h` | US AQI index |
| 2 | Temperature | Temperature | `target_temperature_24h` | °C |
| 3 | Precipitation | **3a** Precipitation amount | `target_precipitation_24h` | mm |
| 3 | Precipitation | **3b** Rain probability | `target_rain_probability_24h` | probability `[0,1]` |
| 4 | Humidity | Humidity | `target_humidity_24h` | % relative humidity |
| 5 | UV Index | UV index | `target_uv_24h` | UV index |
| 6 | Wind | **6a** Wind speed | `target_wind_speed_24h` | km/h historical / m/s live (see §9.5) |
| 6 | Wind | **6b** Wind direction | `target_wind_direction_sin_24h`, `target_wind_direction_cos_24h` | unit-vector components → degrees |

Two decomposition decisions deserve emphasis, because they are a recurring source of confusion:

- **Precipitation amount is not rain probability.** `target_precipitation_24h` is the continuous rainfall at `T + 24h` in millimetres. `target_rain_probability_24h` is a **binary occurrence label**, defined in `prepare_all_targets.py` as `(precipitation.shift(-24) > 0.1).astype(float)`, and modelled as a classification problem whose output is a calibrated probability. They use different models, different metrics and different thresholds.
- **Wind direction is circular.** Direction is modelled as the two components `sin θ` and `cos θ` rather than as degrees, then reconstructed as `atan2(sin, cos) mod 360°`. This avoids the discontinuity at `0°/360°`, where a linear model would treat `359°` and `1°` as `358°` apart instead of `2°`.

---

## 2. System Architecture

AgentWeather has two data paths that meet at the Feature Store, and one serving path that reads from the Model Registry.

- **Live path (hourly).** Three APIs → fuse/align/impute/engineer → `merged_data.csv` → four Hopsworks Feature Groups (`raw_aqi` v2, `raw_weather` v2, `raw_uv` v1, `weather_features` v2). This path provides the **inference window** for the agents.
- **Historical path (one-off backfill, re-runnable).** Open-Meteo archive endpoints → merge → 24-hour target shift → lag/rolling/cyclical feature engineering → chronological split → two Hopsworks Feature Groups (`historical_aqi_features` v1, `historical_multimetric_features` v1). This path provides the **training data** and the **drift reference distribution**.
- **Serving path.** The Forecast Agent loads champion artifacts from the Hopsworks Model Registry (CI mode) or from verified local `registry_artifacts/` (offline mode), adapts the live window in memory to each model's exact training schema, and produces one `T + 24h` point forecast per metric.

```mermaid
flowchart TD
    subgraph SRC["Data Sources"]
        OW["OpenWeather<br/>5-day / 3-hour Forecast API<br/>(live weather)"]
        OMAQ["Open-Meteo<br/>Air Quality API<br/>(live AQI, PM2.5, PM10)"]
        OMUV["Open-Meteo<br/>Forecast API<br/>(live UV index)"]
        OMARC["Open-Meteo ERA5 Archive<br/>+ Historical-Forecast API<br/>(2023-2025 hourly observations)"]
    end

    subgraph ING["Ingestion & Feature Engineering"]
        LIVE["fetch_weather / fetch_aqi / fetch_uv<br/>merge_data.py<br/>hourly alignment, bounded imputation,<br/>circular wind interpolation,<br/>rate-of-change + 3h rolling means"]
        HIST["fetch_historical_data / fetch_historical_auxiliary<br/>merge_historical_data.py<br/>target_engineering.py (shift -24h)<br/>historical_feature_engineering.py (lags, rolling, cyclical)<br/>prepare_training_data / prepare_all_targets (chronological split + 24h purge)"]
    end

    subgraph FS["Hopsworks Feature Store"]
        FGLIVE["raw_aqi v2 · raw_weather v2<br/>raw_uv v1 · weather_features v2<br/><i>live inference window</i>"]
        FGHIST["historical_aqi_features v1<br/>historical_multimetric_features v1<br/><i>training + drift reference</i>"]
    end

    subgraph TRAIN["Model Training, Evaluation & Selection"]
        MODELS["Naive 24h persistence · Random Forest<br/>SARIMAX · LSTM<br/>chronological train/val/test + 24h purge"]
        SELECT["compare_validations · select_best_models<br/>model_promotion (should_promote gate)<br/>promotion_review · phase5_promote_models<br/><i>validation-only selection</i>"]
    end

    REG["Hopsworks Model Registry<br/>aqi_lstm v1 · temperature_sarimax v2<br/>humidity_sarimax v1 · rain_probability_rf v1<br/>weather_multimetric_lstm v1<br/>+ non-selected comparison models"]

    subgraph AGENTS["LangGraph Agentic Reasoning Layer (phase4/)"]
        FA["Forecast Agent<br/>8 sub-target point forecasts"]
        AA["Alert Agent<br/>3 audiences, configurable thresholds"]
        DA["Drift Agent<br/>KS + z-score, RMSE ratio"]
        WRA["Weather Report Agent<br/>Groq LLM + deterministic fallback"]
    end

    subgraph LOGS["Forecast & Monitoring Logs (phase4_storage/)"]
        LG["forecast_ledger.jsonl · shared_state.json<br/>agent_call_log.jsonl · agent_failure_log.jsonl<br/>drift_log.jsonl"]
    end

    DASH["Streamlit Monitoring & Analytics Dashboard<br/>Overview · Forecast Analytics · Explainability<br/>EDA · Agent Activity · Drift Monitoring<br/><i>strictly read-only</i>"]

    subgraph GHA["GitHub Actions Automation"]
        WF1["hourly_ingestion.yml<br/>cron 5 * * * *"]
        WF2["daily_training.yml<br/>cron 43 2 * * *<br/>+ workflow_call"]
    end

    OW --> LIVE
    OMAQ --> LIVE
    OMUV --> LIVE
    OMARC --> HIST
    LIVE --> FGLIVE
    HIST --> FGHIST
    FGHIST --> MODELS --> SELECT --> REG
    FGLIVE --> FA
    REG --> FA
    FA --> AA --> DA
    DA -->|daily OR new alerts| WRA
    DA -->|hourly, no new alerts| LG
    WRA --> LG
    FA --> LG
    AA --> LG
    FGHIST -.->|drift reference| DA
    LG --> DASH
    FGHIST -.-> DASH
    WF1 ==> LIVE
    WF1 ==> AGENTS
    WF2 ==> MODELS
    DA -.->|retrain_triggered == true| WF2
```

### 2.1 Architectural Notes Grounded in the Implementation

- **The live window is small.** `merged_data.csv` holds **103 hourly rows**, against a training reference of 20,865 rows. This is sufficient for the 24-step sequences the LSTMs require, but it constrains long-lag features (see §6.7).
- **The agents do not retrain.** The Drift Agent can *request* a retrain by setting `retrain_triggered`, which the hourly workflow reads and uses to call the training workflow. It never overwrites or re-registers a model itself.
- **Logging is local-first with an opt-in remote path.** `phase4/ledger_store.py` always writes the five local artifacts under `phase4_storage/`, and additionally inserts into proposed Hopsworks Feature Groups (`forecast_ledger` v1, `agent_call_log` v1, `drift_log` v1) when remote writes are enabled. GitHub Actions passes `--enable-remote-writes` explicitly.
- **`agents/` is a compatibility shim.** The real implementation lives in `phase4/`; the `agents/` package re-exports it (`agents/graph.py` imports from `phase4.graph`) so that both import paths resolve.

---

## 3. Phase 1 — Feature Pipeline Development

Phase 1 built the **live** hourly ingestion path. The steps below document data alignment, imputation and feature construction. [Live merge and feature script](merge_data.py)

### 3.1 Data Sources

| Source | Endpoint | Variables | Native Frequency |
|---|---|---|---|
| OpenWeather | `api.openweathermap.org/data/2.5/forecast` | temperature, humidity, pressure, wind speed, wind direction, precipitation, rain probability, weather description | every 3 hours |
| Open-Meteo Air Quality | `air-quality-api.open-meteo.com/v1/air-quality` | `us_aqi`, `pm2_5`, `pm10` | hourly |
| Open-Meteo Forecast | Open-Meteo forecast endpoint | `uv_index` | hourly |

All three are queried at Karachi coordinates (`lat 24.8607`, `lon 67.0011`) with `timezone=Asia/Karachi`. The UV source choice (Open-Meteo rather than OpenWeather) was a documented decision recorded in `DATA_HANDDLING.md`.

**An important honesty point carried forward from Phase 1:** this path collects **forecast** data, not observed history. `DATA_HANDDLING.md` states explicitly that the merged live dataset "must not be treated as historical observed data for model training" — which is precisely why Phase 2 built a separate observed-history path.

### 3.2 Time Alignment and Data Fusion

AQI and UV arrive hourly; weather arrives 3-hourly. `merge_data.py` aligns weather onto the hourly AQI/UV timeline and interpolates it to hourly frequency, then inner-joins the three streams on the overlapping window available across all sources. The recorded pipeline execution produced:

| Quantity | Value |
|---|---|
| AQI records fetched | 120 |
| Weather records fetched | 40 |
| UV records fetched | 120 |
| Merged hourly records | **103** |
| Columns in merged dataset | **22** |
| Duplicate timestamps | 0 |
| Missing values in source features after merge | 0 |
| Window (local time) | `2026-11-21 17:00` → `2026-11-25 23:00` |

### 3.3 Missing-Value Handling and Imputation

Imputation is deliberately **bounded and type-aware**, not a blanket fill:

| Feature group | Method | Limit |
|---|---|---|
| Temperature, humidity, pressure, wind speed, rain probability | time-based linear interpolation, between available observations only | max 2 consecutive rows |
| Wind direction | **circular** interpolation — interpolate `sin θ` and `cos θ` separately, then reconstruct `atan2(sin, cos) mod 360°` | max 2 consecutive rows |
| Precipitation | forward fill, retaining the original 3-hour accumulation semantics | max 2 consecutive rows |
| Weather description (categorical) | forward fill | max 2 consecutive rows |
| `us_aqi`, `pm2_5`, `pm10` | **not interpolated** — original hourly observations retained | — |
| `uv_index` | **not interpolated** — original hourly forecast values retained | — |

Two decisions here are worth calling out as good practice. First, **circular interpolation of wind direction** avoids the `0°/360°` wrap-around error that a linear interpolator would introduce. Second, **AQI and UV are never interpolated**: these are the primary air-quality and UV signals, and fabricating intermediate values would contaminate the very quantities the system is meant to forecast.

### 3.4 Feature Engineering

`merge_data.py` derives, from the fused hourly frame:

- **Time features:** `hour`, `day`, `month`.
- **Rate-of-change features:** `aqi_rate_change`, `pm25_rate_change`, `temperature_rate_change` (first differences).
- **3-hour rolling means:** `aqi_rolling_mean_3h`, `pm25_rolling_mean_3h`, `temperature_rolling_mean_3h`.

The first row of each rate-of-change feature and the first two rows of each 3-hour rolling mean are necessarily `NaN` because the required history does not exist. **These are left as `NaN` rather than filled with zero**, which is documented explicitly in `DATA_HANDDLING.md` as a deliberate choice: a zero rate-of-change is a meaningful physical statement ("no change"), whereas the true value is undefined, and conflating the two would teach a model a false pattern at window boundaries.

The resulting 22-column schema is: AQI (`us_aqi`, `pm2_5`, `pm10`), weather (`temperature`, `humidity`, `pressure`, `wind_speed`, `weather`), precipitation (`precipitation`, `rain_probability`), wind (`wind_direction`), UV (`uv_index`), time (`hour`, `day`, `month`), three rate-of-change features, three rolling means, and `timestamp`.

### 3.5 Data Validation

`merge_data.py` and `verify_hopsworks.py` run explicit checks rather than trusting the merge: duplicate timestamps in each source, original numerical weather observations compared against merged values, original weather descriptions compared, post-merge missing-value counts, duplicate timestamps in the final frame, UV range plausibility, and expected-versus-actual `NaN` counts in engineered features.

### 3.6 Hopsworks Feature Store Integration

`upload_to_hopworks.py` creates or updates four Feature Groups via `get_or_create_feature_group(...)` with `event_time="timestamp"`:

| Feature Group | Version | Records | Contents |
|---|---:|---:|---|
| `raw_aqi` | 2 | 120 | Raw AQI observations from Open-Meteo Air Quality API |
| `raw_weather` | 2 | 40 | Raw weather forecasts from OpenWeather API |
| `raw_uv` | 1 | 120 | Raw hourly UV index forecasts from Open-Meteo |
| `weather_features` | 2 | 103 | Merged AQI + weather + UV features with engineering |

Timestamps are converted from `Asia/Karachi` local time to **UTC before upload**, and verified as UTC-aware on readback. All four Feature Groups were read back successfully as a verification step.

### 3.7 Hourly Ingestion Architecture and Phase 1 Limitations

The hourly cadence is implemented in Phase 5 (`hourly_ingestion.yml`, cron `5 * * * *`) rather than by a local scheduler, so Phase 1's scripts are idempotent CLI steps rather than long-running services. Honest limitations of this phase:

1. **Forecast data, not observations.** The live path ingests API *forecasts*. It is suitable as the inference window but not as training data.
2. **Weather is interpolated from 3-hourly to hourly.** Two of every three hourly weather rows are interpolated, not measured.
3. **Precipitation semantics.** OpenWeather's precipitation field is a 3-hour accumulation. It is forward-filled and explicitly *not* reinterpreted as independent hourly rainfall.
4. **A single short overlapping window.** The merged window is only as long as the intersection of the three sources — 103 rows in the recorded run.
5. **Primary key choice.** `upload_to_hopworks.py` uses `primary_key=["location"]` with `event_time="timestamp"`, whereas the historical uploaders use `primary_key=["timestamp"]`. The two paths are therefore keyed differently.

---

## 4. Phase 2 — Historical Data Backfill and Target Generation

Phase 1 produced a live inference window; Phase 2 produced the **observed history** needed for supervised learning, and the 24-hour-ahead labels.

### 4.1 Historical Data Collection

`fetch_historical_data.py` retrieves three full calendar years, `2023-01-01` → `2025-12-31`, at Karachi coordinates with `timezone=Asia/Karachi`:

| Endpoint | Variables | Output | Rows |
|---|---|---|---:|
| `archive-api.open-meteo.com/v1/archive` | `temperature_2m`, `relative_humidity_2m`, `pressure_msl`, `wind_speed_10m`, `wind_direction_10m`, `precipitation` | `historical_weather.csv` | 26,304 |
| `air-quality-api.open-meteo.com/v1/air-quality` | `us_aqi`, `pm2_5`, `pm10` | `historical_aqi.csv` | 26,304 |
| `historical-forecast-api.open-meteo.com/v1/forecast` (via `fetch_historical_auxiliary.py`) | `uv_index`, `precipitation_probability` | `historical_auxiliary_data.csv` | 26,304 |

`26,304 = 3 years × 8,760/8,784 hours`, i.e. complete hourly coverage with no internal gaps. The auxiliary endpoint is a **historical-forecast** archive rather than a reanalysis archive, which matters for `precipitation_probability` (§4.6).

### 4.2 Historical Pipeline

```mermaid
flowchart LR
    A["historical_weather.csv<br/>26,304 rows"] --> C
    B["historical_aqi.csv<br/>26,304 rows"] --> C
    C["merge_historical_data.py<br/>inner join on timestamp<br/>validate one_to_one"] --> D["historical_merged_data.csv<br/>26,304 rows x 10 cols"]
    D --> E["target_engineering.py<br/>target_aqi_24h = us_aqi.shift(-24)<br/>verify hourly continuity<br/>drop last 24 rows"]
    E --> F["historical_training_data.csv"]
    F --> G["historical_feature_engineering.py<br/>time + cyclical encodings<br/>AQI lags 1,3,6,12,24,48,168<br/>rolling means 3,6,24,168h<br/>wind direction sin/cos<br/>dropna()"]
    G --> H["historical_featured_data.csv<br/>26,112 rows x 30 cols"]
    H --> I["prepare_training_data.py<br/>80/20 chronological split<br/>24-hour purge gap"]
    I --> J["training_data.csv 20,865<br/>testing_data.csv 5,223"]
    D --> K["prepare_all_targets.py"]
    AUX["historical_auxiliary_data.csv<br/>26,304 rows"] --> K
    J -.->|reuse exact split timestamps| K
    K --> L["multi_metric_training_data.csv 20,865 x 21<br/>multi_metric_testing_data.csv 5,223 x 21"]
```

### 4.3 Feature Generation

`historical_feature_engineering.py` expands the merged archive into **30 columns**:

- **Time features:** `hour`, `day_of_week`, `month`.
- **Cyclical encodings:** `hour_sin`, `hour_cos`, `month_sin`, `month_cos` — so that hour 23 and hour 0 are adjacent, and December and January are adjacent.
- **AQI lags:** `aqi_lag_{1,3,6,12,24,48,168}` — including a 168-hour (one-week) lag to capture weekly pollution cycles.
- **AQI rolling means:** `aqi_rolling_mean_{3,6,24,168}h`.
- **Wind direction:** replaced by `wind_direction_sin` / `wind_direction_cos`; the raw degree column is dropped.

`prepare_all_targets.py` builds the multi-metric frame (21 columns) with 12 observation/wind-vector features and 8 targets, joining `uv_index` from the auxiliary archive with `validate="one_to_one"`.

### 4.4 24-Hour Target Shifting

Every target is a `-24` row shift of its source column, so the label at row `t` is the observed value at `t + 24h`:

```python
# target_engineering.py
df["target_aqi_24h"] = df["us_aqi"].shift(-24)

# prepare_all_targets.py
for name, column in targets.items():
    df[f"target_{name}_24h"] = df[column].shift(-24)

df["target_rain_probability_24h"] = (df["precipitation"].shift(-24) > 0.1).astype(float)
```

Two safeguards accompany the shift. First, `target_engineering.py` **asserts strict hourly continuity** before shifting — it reconstructs the expected `date_range` and raises `ValueError` if the actual timestamps differ — because a `-24` *row* shift only equals a `-24` *hour* shift if the index has no gaps. Second, rows whose source value at `t + 24h` is missing are set to `NaN` and then dropped, so no label is ever fabricated.

### 4.5 Forecast-Only Latest 24-Hour Window

The hourly workflow and historical backfill use [the same ingestion entry point](ingest_features.py) and the same alignment, bounded imputation and feature calculations. Live mode anchors recent weather to current observations and publishes the four operational groups. Date-range mode reads the checked-in historical archive or fetches the historical provider endpoints. It writes a feature export, a labelled training export, and a separate forecast-only export.

```bash
python ingest_features.py --start-date 2025-12-28 --end-date 2025-12-31 --output-dir /tmp/agentweather-backfill --fetch-archive
```

The direct provider run verified 96 hourly feature rows, 72 labelled rows and 24 forecast-only rows. Labels match the source observation at the exact target hour. The archive export keeps wind-speed feature values in m/s and wind-speed training targets in km/h, consistent with the existing training target. The original three-year supervised dataset below applies its own 168-hour lag warm-up.

The final 24 rows of the archive have no observable `t + 24h` value and are therefore **removed from the modelling set** (`df.dropna(subset=["target_aqi_24h"])` in Phase 2A; `df.iloc[:-24]` in Phase 2B). The row arithmetic is fully reconciled:

```
26,304  hourly archive rows
  - 168  dropped for the 168-hour AQI lag/rolling warm-up (2023-01-01 00:00 → 2023-01-07 23:00)
  -  24  dropped for the unobservable final 24-hour target window (2025-12-31 00:00 → 23:00)
= 26,112  complete modelling rows
```

The final 24 archive rows have no labels and are excluded from the supervised tables. Live inference uses a separate, current observation window.

### 4.6 Training Data Preparation and the Chronological Split

`prepare_training_data.py` splits at 80% of rows and then **removes a 24-hour purge band** immediately before the split point:

```python
split_index = int(len(df) * 0.80)
train_end   = split_index - 24      # forecast_horizon = 24
train_df = df.iloc[:train_end]      # 20,865 rows
test_df  = df.iloc[split_index:]    #  5,223 rows
assert train_df["timestamp"].max() + pd.Timedelta(hours=24) < test_df["timestamp"].min()
```

`prepare_all_targets.py` then **reuses the exact same split timestamps** for the multi-metric frame, so the AQI task and the multi-metric tasks share one split and one purge band.

| Property | Value |
|---|---|
| Training rows | 20,865 (`2023-01-08 00:00` → `2025-05-26 08:00`) |
| Purged rows | 24 |
| Testing rows | 5,223 (`2025-05-27 09:00` → `2025-12-30 23:00`) |
| Boundary delta | 25.0 hours |
| Overlapping timestamps | 0 |
| Reconciliation | `20,865 + 24 + 5,223 = 26,112` ✓ |

### 4.7 Data Quality and Temporal Integrity

Verified in Phase 6 EDA across all six CSVs: **0** duplicate full rows, **0** duplicate timestamps, **0** invalid timestamps, strictly monotonic 1-hour increments and **0** internal hourly gaps. Five of the six datasets contain **zero** missing cells.

The single exception is **`historical_auxiliary_data.csv::precipitation_probability`**, with **11,602 missing values (44.11%)**. The missingness is structural, not random: `11,534` contiguous leading hours (`2023-01-01 00:00` → `2024-04-25 13:00`) are null because the historical-forecast archive simply does not record the field before `2024-04-25 14:00`; a further `68` hours are null up to `2024-12-06 19:00`, after which the series is complete.

**The modelling consequence was handled correctly.** Rather than impute 44% of a column or truncate the archive to 2024 onwards, Phase 3 **excluded raw `precipitation_probability` from the feature matrix entirely** and instead defined the complete, fully-observed binary target `target_rain_probability_24h = (precipitation.shift(-24) > 0.1)`. `uv_index` from the same file is complete and is used.

### 4.8 Phase 2 Limitations

1. **Reanalysis and historical-forecast sources are mixed.** Weather and AQI come from observation/reanalysis archives; `uv_index` and `precipitation_probability` come from a historical-*forecast* archive. These are not the same kind of quantity.
2. **`wind_speed_10m` is in km/h in this archive**, while the live path supplies m/s. This inconsistency was discovered in Phase 6 and is documented in §9.5 and §13.
3. **A single split, not rolling-origin cross-validation.** One chronological 80/20 split means all validation and test conclusions rest on one particular period — and the test window (`2025-05` → `2025-12`) happens to contain the 2025 monsoon, which shifts the rain base rate from `1.86%` in training to `4.98%` in test.

---

## 5. Phase 3 — Model Training and Evaluation

### 5.1 Model Families

Four families were trained per target, so that every target has both a trivially-reproducible floor and candidates of increasing capacity.

| Family | Implementation | Configuration | Script |
|---|---|---|---|
| **Naive 24-hour persistence** | analytical identity | AQI: `aqi_lag_24`. Multi-metric: `ŷ(t+24h) = max(0, x(t))` | `baseline_model.py`, in-script baselines |
| **Random Forest** | `sklearn` | AQI regressor: `n_estimators=100`, `random_state=42`. Multi-metric regressors: `n_estimators=100`. Rain classifier: `RandomForestClassifier(n_estimators=150, max_depth=18, class_weight="balanced_subsample")` | `random_forest_model.py`, `train_multimetric_rf.py`, `evaluate_rain_classifier_candidate.py` |
| **SARIMAX** | `statsmodels` | `order=(0,0,0)`, `seasonal_order=(0,0,0,0)`, `trend="c"`, 12 standardised exogenous regressors | `sarimax_model.py`, `train_weather_sarimax.py` |
| **LSTM** | TensorFlow / Keras | `Input(24, n_features)` → `LSTM(32, return_sequences=True)` → `Dropout(0.2)` → `LSTM(16)` → `Dense(16, relu)` → `Dense(n_targets)`; Adam, MSE, `epochs=15`, `batch_size=64`, `EarlyStopping(monitor="val_loss", patience=3)` | `lstm_model.py`, `train_multimetric_lstm.py` |

A methodological note on the SARIMAX models: with `order=(0,0,0)` and `trend="c"`, SARIMAX reduces to an **exogenous linear regression with an intercept** on standardised inputs. It carries no autoregressive or seasonal-differencing terms. This is not a flaw — it is why Phase 6 can decompose its predictions *exactly* (§9.3) — but it means "SARIMAX" here should be read as "a linear exogenous model fitted through the SARIMAX state-space API", not as a classical ARIMA-family time-series model.

The LSTM feature sets are deliberately narrow. The AQI LSTM uses **8 features** (`us_aqi`, `pm2_5`, `pm10`, `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `aqi_lag_24`, `aqi_rolling_mean_24h`); the AQI Random Forest uses all **28**; the weather SARIMAX models use **12**; the multi-metric LSTM and the rain classifier use **19**.

### 5.2 Time-Based Train / Validation / Test Methodology

Three separate levels of temporal hygiene were applied:

1. **Test isolation (Phase 2).** `testing_data.csv` / `multi_metric_testing_data.csv` were carved off chronologically with a 24-hour purge band and were **not** used for any selection decision.
2. **Validation split (Phase 3).** Within the 20,865 training rows, the last 20% are held out chronologically as the validation set. `train_multimetric_rf.py` and `train_multimetric_lstm.py` additionally apply a **second 24-row purge** at this inner boundary (`fit_end = split - 24`). `lstm_model.py` performs the chronological 80/20 split without an inner purge, and supplies the preceding 23 training rows only as sequence context for the first validation sequence.
3. **Refit on full training data.** After the validation comparison, the final artifacts are refit on the complete training set — the multi-metric LSTM refits for exactly `best_epoch = argmin(val_loss) + 1` epochs, so the epoch count is itself chosen on validation rather than on test.

### 5.3 The 24-Hour Purge Strategy

A 24-hour-ahead target creates a specific leakage risk: if row `t` is in training and row `t+24h` is in validation, the training label *is* the validation input. Removing the 24 rows that straddle each split boundary eliminates the overlap. Verified outcome at the outer boundary: boundary delta `25.0` hours, `0` overlapping timestamps. The rain classifier's monsoon-holdout evaluation records the same discipline: `training_rows: 12936`, `purged_rows: 24`, `validation_rows: 2952`.

### 5.4 Naive Baseline Comparison

Every target was compared against 24-hour persistence, and the promotion rule (`model_promotion.py::should_promote`) requires a candidate to beat **both** the registered incumbent **and** the Naive baseline:

```python
if not incumbent_improved:
    return False, "Candidate does not improve the registered model."
if not baseline_beaten:
    return False, "Candidate does not beat the naive baseline."
return True, "Candidate qualifies for a new registry version."
```

This rule is the reason three sub-targets ship a baseline. It was not relaxed to make the system look more ML-driven.

### 5.5 Metrics

- **Regression targets:** MAE, RMSE, R². RMSE is the selection metric (`direction="lower"`).
- **Wind direction:** sin/cos MAE/RMSE/R², a combined **vector** MAE/RMSE/R² (the selection metric), and **circular MAE/RMSE in degrees** for interpretability.
- **Rain probability:** precision, recall, F1 at a decision threshold, **PR-AUC** (appropriate for a `~2–5%` positive class, where ROC-AUC is optimistic), plus probability MAE/RMSE/R² treating the binary label as a `{0,1}` target (a Brier-style score).

### 5.6 Validation Results — All Candidates per Target

**AQI** (`validation_model_comparison.csv`, validation split):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **LSTM** | **13.1765** | **17.6329** | **0.5360** |
| Random Forest | 13.3464 | 17.6929 | 0.5328 |
| Naive Baseline | 19.7414 | 25.7781 | 0.0083 |
| SARIMAX | 20.5010 | 25.8575 | 0.0022 |

**Multi-metric targets** (`multimetric_results/final_validation_comparison.csv`; winner in bold):

| Metric | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Temperature | **SARIMAX** | **0.8240** | **1.1174** | **0.9567** |
| Temperature | Naive | 0.8817 | 1.1920 | 0.9507 |
| Temperature | RF | 0.9655 | 1.2968 | 0.9417 |
| Temperature | LSTM | 1.1459 | 1.5149 | 0.9206 |
| Humidity | **SARIMAX** | **10.2606** | **13.9065** | **0.6343** |
| Humidity | Naive | 10.3690 | 14.8586 | 0.5825 |
| Humidity | RF | 11.2252 | 15.0023 | 0.5744 |
| Humidity | LSTM | 11.7402 | 15.7034 | 0.5351 |
| Precipitation | **Naive** | **0.000144** | **0.003792** | −1.0014 |
| Precipitation | SARIMAX | 0.020835 | 0.026722 | −98.40 |
| Precipitation | LSTM | 0.022027 | 0.030959 | −131.69 |
| Precipitation | RF | 0.013934 | 0.046035 | −293.997 |
| UV | **Naive** | **0.02919** | **0.12033** | **0.99738** |
| UV | SARIMAX | 0.12934 | 0.17806 | 0.99426 |
| UV | RF | 0.08896 | 0.22934 | 0.99048 |
| UV | LSTM | 0.33067 | 0.46633 | 0.96074 |
| Wind speed | **Naive** | **2.6494** | **3.4591** | **0.1603** |
| Wind speed | SARIMAX | 3.2507 | 4.0622 | −0.1580 |
| Wind speed | RF | 4.5079 | 5.3522 | −1.0103 |
| Wind speed | LSTM | 4.6244 | 5.4648 | −1.0921 |
| Wind direction (vector) | **LSTM** | **0.3129** | **0.4228** | **0.5682** |
| Wind direction (vector) | SARIMAX | 0.3157 | 0.4342 | 0.5517 |
| Wind direction (vector) | RF | 0.3386 | 0.4516 | 0.5149 |
| Wind direction (vector) | Naive | 0.3265 | 0.5119 | 0.3752 |

**Rain probability** — monsoon chronological holdout (`2024-07-01` → `2024-10-31`), `rain_validation_metrics.json`:

| Candidate | Precision | Recall | F1 | PR-AUC | Prob. RMSE | Prob. MAE | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF @ threshold `0.15` (candidate) | 0.2422 | 0.3949 | **0.3002** | **0.2083** | **0.2148** | 0.0894 | 0.0841 |
| RF @ threshold `0.05` (registered incumbent) | 0.1278 | 0.7389 | 0.2178 | **0.2083** | **0.2148** | 0.0894 | 0.0841 |
| Naive 24h binary persistence | 0.3057 | 0.3057 | **0.3057** | 0.1304 | 0.2718 | 0.0738 | −0.4665 |

Holdout composition: `validation_rows: 2952`, `validation_rain_events: 157`.

### 5.7 Final Model Selection per Forecast Target

The following table is the authoritative selection summary, reconciled across `multimetric_results/final_model_selection.json`, `promotion_review.json`, `phase3_status.json` and `phase4/forecast_agent.py`. **All scores in this table are validation scores** — the metrics on which selection was actually made.

| Metric / Target | Selected Model | Model Family | Registry Artifact | Validation Result (selection metric) | Selection Status | Rationale |
|---|---|---|---|---|---|---|
| **AQI** | LSTM | Deep learning | `aqi_lstm` v1 | RMSE **17.6329**, MAE 13.1765, R² 0.536 | `EXISTING_CHAMPION` | Best validation RMSE; beats Naive (25.7781) by 32% and narrowly beats RF (17.6929) |
| **Temperature** | SARIMAX `(0,0,0)` + trend | Statistical / linear exogenous | `temperature_sarimax` v2 | RMSE **1.1174**, MAE 0.8240, R² 0.9567 | `EXISTING_CHAMPION` | Best validation RMSE; beats Naive (1.1920) and both ML families |
| **Humidity** | SARIMAX `(0,0,0)` + trend | Statistical / linear exogenous | `humidity_sarimax` v1 | RMSE **13.9065**, MAE 10.2606, R² 0.6343 | `EXISTING_CHAMPION` | Best validation RMSE; beats Naive (14.8586) and both ML families |
| **Precipitation (mm)** | **Naive 24h persistence** | Baseline identity | *none selected*; `precipitation_sarimax` v1 kept as comparison | RMSE **0.003792** | `RETAIN_BASELINE` | No ML model beat the baseline: best ML RMSE was 7× worse (SARIMAX 0.026722) |
| **Rain probability** | Random Forest classifier | Classical ML | `rain_probability_rf` v1 | PR-AUC **0.2083**, probability RMSE **0.2148**; F1 0.3002 @ `0.15` | `EXISTING_CHAMPION` *(`promotion_candidate: false`)* | Beats Naive on probability RMSE (0.2148 vs 0.2718) and PR-AUC (0.2083 vs 0.1304); see §5.9 |
| **UV Index** | **Naive 24h persistence** | Baseline identity | *none selected*; `uv_sarimax` v1 kept as comparison | RMSE **0.12033**, R² 0.99738 | `RETAIN_BASELINE` | No ML model beat the baseline (best ML: SARIMAX 0.17806) |
| **Wind speed** | **Naive 24h persistence** | Baseline identity | *none selected*; `wind_speed_sarimax` v1 kept as comparison | RMSE **3.4591**, R² 0.1603 | `RETAIN_BASELINE` | No ML model beat the baseline; every ML family scored **negative validation R²** |
| **Wind direction** | Multi-target LSTM (sin & cos heads) | Deep learning | `weather_multimetric_lstm` v1 | Vector RMSE **0.4228**, vector MAE 0.3129, R² 0.5682 | `EXISTING_CHAMPION` | Best validation vector RMSE; beats Naive (0.5119) and SARIMAX (0.4342) |

### 5.8 Why Three Targets Use Naive Persistence — Honestly Explained

Three of the eight sub-targets are **not** served by a trained ML model. This is a real and deliberate outcome of the promotion rule, and each case has a distinct physical explanation.

**Precipitation amount (mm).** The target is severely zero-inflated: `93.66%` of hourly observations are exactly `0.0 mm`, skewness is `+26.62`, and `|r| ≤ 0.10` against every other feature. The validation window happens to be almost entirely dry, so persistence (predicting `0.0`) achieves RMSE `0.003792` — essentially perfect *on that window*. Every ML model, trying to fit a signal, produces small non-zero predictions and is penalised. Note carefully that **all four models have negative or near-zero validation R²** here (Naive `−1.0014`): the baseline wins on RMSE while explaining no variance at all. The honest reading is not "persistence forecasts rain well" but "**on a near-dry window, predicting no change is hard to beat, and none of the models learned a usable rainfall-amount signal.**" This is why rain *probability* is modelled separately as a classification problem.

**UV index.** UV is an almost perfectly deterministic astronomical function of hour and day-of-year, modulated by cloud. At a 24-hour horizon the sun is in nearly the same position, so `uv(t)` is an excellent estimate of `uv(t+24h)`: Naive validation R² is `0.99738` with RMSE `0.12033`. The trained models do capture the diurnal cycle (SARIMAX R² `0.99426`) but add estimation noise on top of an already near-exact identity. **There is simply very little residual signal left to learn.**

**Wind speed.** This is the genuinely weak case. Naive RMSE `3.4591` with R² `0.1603` is a poor forecast in absolute terms — but **every ML family did worse, with negative R²** (SARIMAX `−0.158`, RF `−1.010`, LSTM `−1.092`), meaning they performed worse than predicting the mean. Hourly 10-metre wind speed at a 24-hour horizon is dominated by mesoscale sea-breeze and synoptic variability that is not recoverable from the 12–19 local features available. The baseline was retained because it was the least-bad option, **not because wind-speed forecasting is solved**.

In all three cases the comparison SARIMAX models (`precipitation_sarimax` v1, `uv_sarimax` v1, `wind_speed_sarimax` v1) **remain registered but are not used for the selected forecast**. The Forecast Agent still computes their predictions and records them in the ledger's `comparison_model_prediction` field for transparency (e.g. for wind speed on the latest run: Naive `3.77 m/s` versus SARIMAX `6.6792`).

### 5.9 The Rain-Probability Champion Selection — Stated Precisely

This is the most nuanced decision in the project and is easy to misreport, so it is stated exactly.

**What the Random Forest wins.** On continuous probability quality over the same monsoon holdout, RF beats Naive binary persistence decisively:

- PR-AUC: **0.2083** (RF) vs **0.1304** (Naive) — a 60% relative improvement in ranking quality.
- Probability RMSE: **0.2148** (RF) vs **0.2718** (Naive).
- Probability R²: **0.0841** (RF) vs **−0.4665** (Naive).

**What the Random Forest does not win.** On *thresholded binary* F1, the candidate monsoon threshold `0.15` reaches F1 `0.30024`, while Naive binary persistence reaches F1 `0.30573`. The baseline is ahead by `0.0055` F1.

**Hence the two apparently contradictory flags in the artifacts, both correct:**

- `promotion_review.json` → `"status": "EXISTING_CHAMPION"`, `"champion": "Random Forest (probability) / Naive persistence (binary F1)"`. RF is the selected and served model for continuous rain probability, and `phase4/forecast_agent.py` executes `rain_probability_rf` v1 in production.
- `final_model_selection.json` → `"promotion_candidate": false`. This means **no new registry version was promoted**, for two independent reasons: (i) the candidate's thresholded F1 does not beat the Naive baseline, so `should_promote` returns `False` under `by_f1`; and (ii) the candidate and the registered incumbent are **the same model** — `rain_classifier_rf.pkl` and `rain_classifier_rf_monsoon_candidate.pkl` share an identical MD5 (`454f4827e759`) and produce probabilities differing by at most `1.11e-16`. There was therefore nothing new to register.

**What actually changed was the decision threshold, not the model.** At `0.15` the operating point is precision `0.2422` / recall `0.3949` / F1 `0.3002`; at the registered `0.05` it is precision `0.1278` / recall `0.7389` / F1 `0.2178`. The threshold `0.15` improves F1 over `0.05` (`0.3002 > 0.2178`) by trading a large amount of recall for precision. Because threshold `0.15` was validated on the monsoon holdout but **threshold `0.05` remains the registered incumbent**, the Forecast Agent records *both* in every ledger entry (`monsoon_validated_threshold: 0.15`, `registered_incumbent_threshold: 0.05`) and reports the binary decision under each, rather than silently picking one.

Finally, note the base rate: `157` rain events in `2,952` validation hours, and `4.98%` positives in test versus `1.86%` in training. **Rain probability remains a low-precision minority-class problem**, and the absolute F1 of `~0.30` should be read in that light.

### 5.10 Held-Out Test Results — Reported Separately, Never Used for Selection

These figures were computed **after** selection and played no part in it. They are reported separately so that validation and test are never conflated.

**AQI** (`final_test_comparison.csv`):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 9.5795 | 13.6621 | **0.5957** |
| **LSTM (selected)** | 10.0210 | 14.3447 | 0.5543 |
| Naive Baseline | 13.6621 | 19.8503 | 0.1465 |
| SARIMAX | 16.4007 | 21.2810 | 0.0191 |

**An honest observation:** on the held-out test set the Random Forest (RMSE `13.6621`, R² `0.5957`) outperforms the selected LSTM (RMSE `14.3447`, R² `0.5543`). On validation the ordering was reversed, and by a very small margin (`17.6329` vs `17.6929` — a `0.34%` RMSE difference). This is exactly the kind of near-tie where validation ranking is not a reliable predictor of test ranking. The selection was nonetheless **not** revised, because revising a champion on test performance would convert the held-out set into a second validation set and destroy the only unbiased estimate the project has. The correct conclusion to record is that **AQI model choice between LSTM and RF is not resolved by this single split**, and §13 lists rolling-origin cross-validation as the remedy.

**Multi-metric targets** (`final_aligned_test_comparison.csv`, LSTM-aligned 5,200-row subset; selected model in bold):

| Metric | Naive MAE / RMSE / R² | RF MAE / RMSE / R² | SARIMAX MAE / RMSE / R² | LSTM MAE / RMSE / R² |
|---|---|---|---|---|
| Temperature | 0.6608 / 1.0467 / 0.9361 | 0.6964 / 1.0361 / 0.9374 | **0.7046 / 1.0411 / 0.9368** | 1.0887 / 1.4276 / 0.8811 |
| Humidity | 6.6515 / 10.8225 / 0.7522 | 6.9127 / 10.5336 / 0.7652 | **6.9956 / 10.2270 / 0.7787** | 7.9042 / 11.5363 / 0.7184 |
| Precipitation | **0.1095 / 0.8152 / −0.8749** | 0.0950 / 0.5898 / 0.0185 | 0.0932 / 0.5917 / 0.0123 | 0.0798 / 0.5919 / 0.0115 |
| UV | **0.1866 / 0.5912 / 0.9356** | 0.2167 / 0.5599 / 0.9422 | 0.2415 / 0.5710 / 0.9399 | 0.3698 / 0.6463 / 0.9230 |
| Wind speed | **2.6019 / 3.5228 / 0.4183** | 3.4795 / 4.5126 / 0.0456 | 3.3172 / 4.1619 / 0.1882 | 4.3532 / 5.2603 / −0.2969 |
| Wind direction (vector) | 0.2600 / 0.4338 / 0.5139 | 0.2852 / 0.4083 / 0.5687 | 0.2782 / 0.3911 / 0.6048 | **0.2888 / 0.4196 / 0.5446** |

**Wind direction in degrees** (`wind_direction_comparison.json`, aligned test): SARIMAX circular MAE `24.74°`, Naive `25.52°`, RF `27.79°`, **LSTM (selected) `28.50°`**.

**Rain probability** (test, `rain_classifier_monsoon_candidate.json`): RF @ `0.15` → precision `0.1546`, recall `0.3615`, F1 `0.2166`, PR-AUC `0.1506`, probability RMSE `0.2156`. RF @ `0.05` → F1 `0.2135`. Naive → precision `0.2519`, recall `0.2500`, F1 `0.2510`, PR-AUC `0.1003`, probability RMSE `0.2726`. **RF retains its PR-AUC and probability-RMSE advantage on test; Naive again leads on thresholded F1.**

Two further honest observations from the test table. First, **precipitation amount reverses on test**: Naive RMSE degrades to `0.8152` with R² `−0.8749`, while the ML models reach `~0.59` with R² `~0.01`. The test window contains the 2025 monsoon, where persistence fails badly. The selected baseline is therefore **the right choice by the stated validation-only protocol but demonstrably not the better model on the wetter test period** — a direct consequence of selecting on a near-dry validation window. Second, **wind direction**: SARIMAX achieves the best test vector RMSE (`0.3911`) and circular MAE (`24.74°`), ahead of the selected LSTM. Again the validation margin was thin (`0.4228` vs `0.4342`).

### 5.11 Model Registry Integration

`register_models.py`, `register_weather_models.py` and `register_remaining_models.py` publish artifacts plus a `metadata.json` (target, feature list, horizon, framework, selection note, validation metrics) to the Hopsworks Model Registry. Verified local copies live under `registry_artifacts/`, which Phase 6 confirmed match byte-for-byte by MD5.

| Registry Model | Version | Role |
|---|---:|---|
| `aqi_lstm` | 1 | **Selected** — AQI |
| `temperature_sarimax` | 2 | **Selected** — Temperature |
| `humidity_sarimax` | 1 | **Selected** — Humidity |
| `rain_probability_rf` | 1 | **Selected** — Rain probability |
| `weather_multimetric_lstm` | 1 | **Selected** — Wind direction (and multi-target comparison) |
| `precipitation_sarimax` | 1 | Registered comparison (not selected) |
| `uv_sarimax` | 1 | Registered comparison (not selected) |
| `wind_speed_sarimax` | 1 | Registered comparison (not selected) |
| `aqi_random_forest` | 1 | Registered comparison (not selected) |
| `aqi_sarimax` | 1 | Registered comparison (not selected) |

`phase3_status.json` records: *"Existing model versions and artifacts verified; no existing versions overwritten or deleted"* and *"Validation-only comparison and promotion gate verified; no automatic registry mutation executed"*, with `pending_items: []`.

---

## 6. Phase 4 — LangGraph Multi-Agent System

Phase 4 adds an agentic reasoning layer on top of Phases 1–3 **without modifying any Phase 1–3 file**. Its design documentation is [`PHASE4_DOCUMENTATION.md`](PHASE4_DOCUMENTATION.md).

### 6.1 Graph Architecture and Shared State

The graph is a LangGraph `StateGraph` compiled in `phase4/graph.py`. All four agents read and write one typed state object, `AgentWeatherState` (`phase4/state.py`), alongside the record schemas `ForecastEntry`, `AlertEntry`, `AgentCallLogEntry` and `DriftLogEntry`.

Observed state keys (from `phase4_storage/shared_state.json`): `run_id`, `run_type`, `run_timestamp`, `feature_timestamp`, `target_timestamp`, `forecasts`, `alerts`, `new_alerts_triggered`, `weather_report`, `weather_report_source`, `drift_detected`, `retrain_triggered`, `node_statuses`.

```mermaid
flowchart TD
    START(["Run start<br/>run_phase4_agents.py --run-type {hourly|daily}"]) --> RESTORE

    RESTORE["Restore prior shared state<br/>1. phase4_storage/shared_state.json<br/>2. forecast_ledger.jsonl reconstruction<br/>3. remote Hopsworks forecast_ledger v1<br/>(stateless-runner fallback chain)"]

    RESTORE --> FA

    FA["<b>forecast_agent</b><br/>load live window (weather_features v2<br/>or merged_data.csv; records feature_source)<br/>in-memory schema adaptation via feature_adapter.py<br/>8 features aqi_lstm / 12 SARIMAX / 19 multimetric+RF<br/>produce 8 point forecasts at T+24h<br/>write Forecast Ledger"]

    FA --> AA

    AA["<b>alert_agent</b><br/>evaluate 8 forecasts against<br/>DEFAULT_ALERT_THRESHOLDS<br/>emit 3 audience-specific alerts per hazard:<br/>general_public / sensitive_groups / outdoor_workers<br/>set new_alerts_triggered"]

    AA --> DA

    DA["<b>drift_agent</b><br/>data drift: 2-sample KS + z-score<br/>over 9 monitored features<br/>model drift: recent RMSE / validation RMSE<br/>write Drift Log; may set retrain_triggered"]

    DA --> COND{"should_run_weather_report<br/>run_type == 'daily'<br/><b>OR</b> new_alerts_triggered"}

    COND -->|true| WRA["<b>weather_report_agent</b><br/>synthesise one news-style 24h bulletin<br/>Groq llama-3.3-70b-versatile<br/>deterministic fallback on missing key / API error<br/>log prompt, response, latency_ms, status, error"]

    COND -->|"false<br/>(hourly, no new alerts)"| SKIP["weather_report_agent SKIPPED<br/>node status =<br/>SKIPPED_HOURLY_NO_NEW_ALERT"]

    WRA --> PERSIST
    SKIP --> PERSIST

    PERSIST["Persist updated shared state<br/>shared_state.json + 5 local artifacts<br/>(+ optional remote Feature Group inserts<br/>when AGENTWEATHER_ENABLE_REMOTE_WRITES=true)"]

    PERSIST --> END(["Run end<br/>exit 0 on success, non-zero on error"])
```

### 6.2 Forecast Agent

`phase4/forecast_agent.py` is the only agent that touches models.

- **Feature source.** It reads the latest live window from Hopsworks `weather_features` v2 when `--use-remote-hopsworks` is set, otherwise from local `merged_data.csv`, and **records which source was used** in `feature_source`.
- **Schema adaptation.** `phase4/feature_adapter.py` performs a pure in-memory transformation from the Phase 1 live schema to each model's exact training schema. The four schemas are: **8** features for `aqi_lstm`, **12** for the weather SARIMAX models, and **19** for both `weather_multimetric_lstm` and `rain_probability_rf`. No file is rewritten.
- **Artifact resolution.** `_resolve_registry_artifact_dir()` downloads from the Hopsworks Model Registry in remote mode and **never silently falls back to local artifacts** — a missing or undownloadable model raises. In offline mode it loads from verified `registry_artifacts/<model>/`. This behaviour is covered by test 08.
- **Inference per metric.** AQI: scale an 8-feature × 24-step sequence, predict, inverse-transform. Temperature / humidity: single exogenous SARIMAX step on 12 standardised features, with humidity clamped to `[0, 100]%`. Precipitation / UV / wind speed: `max(0, x(t))` persistence, with the registered comparison SARIMAX prediction also computed and stored. Rain probability: `predict_proba(X)[0,1]` on 19 features. Wind direction: predict `sin`/`cos` from a 24 × 19 sequence and reconstruct `atan2(sin, cos) mod 360°`.
- **Output.** Exactly one `T + 24h` point forecast per metric, where `target_timestamp = feature_timestamp + 24h`.

### 6.3 Alert Agent

`phase4/alert_agent.py` evaluates each forecast against `DEFAULT_ALERT_THRESHOLDS` in `phase4/config.py`. When a hazard level triggers, it emits **three** alerts — one each for `general_public`, `sensitive_groups` and `outdoor_workers` — carrying `metric`, `predicted_value`, `unit`, `severity`, `reason`, `audience`, `recommended_action`, `forecast_timestamp` and `threshold_source`.

The project brief does not prescribe numeric cutoffs, so thresholds are sourced from published domain standards and remain configurable. Each is attributed in the config's `source` field:

| Metric | Thresholds | Attributed Source |
|---|---|---|
| AQI | `≥101` unhealthy for sensitive groups; `≥151` unhealthy; `≥201` very unhealthy; `≥301` hazardous | US EPA AQI breakpoints (40 CFR Part 58, App. G) |
| Temperature | `≥35 °C` high heat; `≥40 °C` extreme heat; `≤10 °C` low temperature | PMD / WMO Karachi heat advisories |
| Precipitation | `≥2.5 mm` moderate rain; `≥10 mm` heavy rain | WMO / NDMA rainfall intensity |
| Rain probability | `≥0.15` rain watch; `≥0.60` high likelihood | Phase 3 monsoon-validated threshold + high-confidence advisory |
| Humidity | `≥85%` very high; `≤20%` very low | NOAA / OSHA thermal comfort |
| UV index | `≥6` high; `≥8` very high; `≥11` extreme | WHO / WMO Global Solar UV Index guide |
| Wind speed | `≥10.8 m/s` strong wind; `≥17.2 m/s` gale | WMO Beaufort scale |
| Wind direction | sector `0°–75°` (N/NE continental flow) **and** wind speed `≥8 m/s` | Karachi regional synoptic dust-transport sector |

The alert layer is **deterministic rule evaluation, not learned reasoning**, and the report does not claim otherwise.

### 6.4 Weather Report Agent

`phase4/weather_report_agent.py` produces one news-style 24-hour bulletin synthesising all eight forecasts and any triggered alerts. It calls the Groq Chat Completions API (`GROQ_MODEL`, default `llama-3.3-70b-versatile`) through `phase4/llm_client.py`, which implements retry, latency measurement, and a **deterministic template fallback** used whenever `GROQ_API_KEY` is unset or the API errors. Every call — successful or not — is logged with `prompt`, `response`, `latency_ms`, `status`, `error` and `model`; failures are additionally written to `agent_failure_log.jsonl`.

The conditional edge runs the bulletin on the daily schedule, when a hazard first appears, when its severity changes, or when it returns after clearing. Each run keeps active advisories visible. Continuing alerts at the same severity do not regenerate the hourly bulletin.

### 6.5 Drift Agent

`phase4/drift_agent.py` performs two independent checks, configured in `DEFAULT_DRIFT_CONFIG`.

**Data drift** — for each of nine monitored features (`us_aqi`, `pm2_5`, `pm10`, `temperature_2m`, `relative_humidity_2m`, `pressure_msl`, `wind_speed_10m`, `precipitation`, `uv_index`): the two-sample Kolmogorov–Smirnov statistic (`scipy.stats.ks_2samp`) against the Phase 3 training distribution, and the standardised mean shift `z = |μ_live − μ_ref| / σ_ref`. Drift is flagged only if **all three** conditions hold:

```python
drift_detected = bool(
    (ks_stat >= 0.35 and ks_pval <= 0.01) and (z_shift >= 2.5)
)
```

**Model drift** — matches historical Forecast Ledger entries by `target_timestamp` against verified actual observations across all eight metrics, including 2-D sin/cos vector RMSE for wind direction and a Brier-style probability RMSE against `(precipitation > 0.1)` for rain probability. With at least `min_matched_observations = 3` matches it computes `RMSE_recent / RMSE_validation` against a threshold of `1.35`. **When actual `T + 24h` observations do not yet exist it records `status="insufficient_observations"` and never fabricates future actuals.**

On drift the agent logs the event and sets `retrain_triggered`. GitHub Actions uses that output to invoke training and open an assigned GitHub issue. The recipient defaults to the repository owner. No breach occurred in the latest live run, so the two dependent jobs skipped.

### 6.6 Persistent Logs and Shared-State Persistence

`phase4/ledger_store.py` writes the local run artifacts under `phase4_storage/` and supports inserts into three Hopsworks Feature Groups. The hourly workflow enables those inserts.

| Artifact | File | Proposed Feature Group | Recorded Lines |
|---|---|---|---:|
| **Forecast Ledger** | `forecast_ledger.jsonl` | `forecast_ledger` v1 | **64** |
| **Shared state** | `shared_state.json` | — | 1 snapshot |
| **Agent Call Log** | `agent_call_log.jsonl` | `agent_call_log` v1 | **4** |
| **Agent Failure Log** | `agent_failure_log.jsonl` | `agent_call_log` v1 | **4** |
| **Drift Log** | `drift_log.jsonl` | `drift_log` v1 | **136** |

Each ledger entry carries `run_id`, `metric`, `forecast_value`, `unit`, `feature_timestamp`, `target_timestamp`, `forecast_horizon_hours`, `model_name`, `model_version`, `model_family`, `promotion_candidate`, `selection_status` and a `metadata` block (validation score, current observed value, comparison-model prediction, thresholds, compass direction, raw sin/cos). This is what makes every served number auditable after the fact.

**State restoration.** The hourly run reads forecasting history from `forecast_ledger` v1 for model drift. A linked `forecast_ledger_state` v1 group stores a compressed copy of the complete per-run LangGraph state under the same run ID. A new runner restores the latest completed checkpoint. The dashboard matches the checkpoint to its displayed forecast, so active alerts and agent outcomes remain visible even when no new bulletin runs.

### 6.7 Remote Versus Local Storage Behaviour

| Concern | Local / offline mode | Remote mode (`--use-remote-hopsworks`) |
|---|---|---|
| Feature window | `merged_data.csv` (103 rows) | Hopsworks `weather_features` v2 |
| Model artifacts | verified `registry_artifacts/` | Hopsworks Model Registry download; **no silent local fallback** |
| Log writes | always local JSONL | local **plus** Feature Group inserts only when `AGENTWEATHER_ENABLE_REMOTE_WRITES=true` (default `false`) |
| State restoration | local files | Hopsworks Forecast Ledger checkpoint; legacy ledger recovery when that group has no completed checkpoint |

### 6.8 Automated Test Suite

`tests/test_phase4_agents.py` contains **13 unit and integration tests** covering feature-schema alignment, model loading and the 24-hour horizon, alert rules and audiences, LLM success *and* fallback logging, both drift paths, end-to-end graph execution and logging, package exports with remote writes disabled by default, no-silent-local-fallback, drift use of the live window from shared state, schema/timezone/error surfacing, state reconstruction from local and remote ledgers, model drift for wind direction and rain probability, and CLI exit codes.

### 6.9 Phase 4 Known Limitations

1. **Model drift cannot evaluate a fresh forecast.** Because forecasts target `T + 24h`, a new forecast stays `insufficient_observations` (`pending_evaluation_awaiting_actual_observations`) until the actuals arrive. All 64 recorded model-drift checks are in this state.
2. **The 168-hour AQI lag exceeds the live buffer.** The live window is 103 rows, so `aqi_lag_168` uses backward/forward edge imputation. The two lag/rolling features actually consumed by `aqi_lstm` v1 — `aqi_lag_24` and `aqi_rolling_mean_24h` — are fully observed over the final 79+ rows.
3. **Remote log writes are gated off by default**, pending explicit approval to create the three Feature Groups.
4. **Alert reasoning is rule-based.** Thresholds are fixed configuration, not learned.
5. **`phase5_promote_models.py` records `activation_requires_phase4_pin_update: True`.** The Forecast Agent pins model names and versions in code, so a newly registered version cannot become active without a manual pin update.

---

## 7. Phase 5 — Automation and MLOps

### 7.1 GitHub Actions Architecture

Two workflows, with the first able to call the second:

| Workflow | File | Triggers | Runner / Timeout |
|---|---|---|---|
| **Hourly Feature Ingestion & Agentic Pipeline** | `.github/workflows/hourly_ingestion.yml` | `schedule: hourly at minute 23, with a separate 02:23 UTC report trigger`; `workflow_dispatch` with a `run_type` choice (`auto` / `hourly` / `daily`) | `ubuntu-latest`, 45 min |
| **Daily & Drift-Triggered Model Training Pipeline** | `.github/workflows/daily_training.yml` | `schedule: cron "43 2 * * *"`; `workflow_call`; `workflow_dispatch` | `ubuntu-latest`, 90 min |

Both use Python 3.10 with `pip` caching keyed on `requirements-ci.txt`, and both set `concurrency` groups (`agentweather-hourly-ingestion`, `agentweather-daily-training`) with `cancel-in-progress: false` — so overlapping scheduled runs queue rather than cancel each other, which matters because both write to the Feature Store.

### 7.2 Hourly Ingestion Workflow

Steps, in order:

1. Checkout; set up Python 3.10 with pip cache.
2. Install `requirements-ci.txt`.
3. **Validate required secrets** — fail fast if `HOPSWORKS_API_KEY` or `OPENWEATHER_API_KEY` is empty (values masked).
4. **Wait for active Hopsworks materialisation jobs** — poll `offline_fg_materialization` executions every 20 s for up to 600 s, raising on timeout, to avoid writing while a materialisation is in flight.
5. Run `python ingest_features.py --publish`. A fresh staging directory isolates the batch. Weather, AQI and UV validations run before the shared feature merger and Hopsworks publishing.
6. Run the four-agent graph with remote history and checkpoint writes. The drift reference is `multi_metric_training_data.csv`, verified against the 20,865 training rows of the historical Feature Store group.
7. Extract the drift output. On a threshold breach, the workflow requests training and opens an assigned GitHub issue.

The 02:23 UTC schedule requests the daily weather report even if GitHub starts the job late. The remaining hourly triggers request hourly mode. A manual dispatch can select either mode explicitly.

### 7.3 Daily Training Workflow

1. Checkout, Python 3.10, install CI dependencies.
2. Validate `HOPSWORKS_API_KEY`.
3. Wait for active Hopsworks materialisation jobs (same guard).
4. Run and upload the full historical EDA before the training scripts. The artifact includes the summary and ten plots.
5. **Record the training-run start epoch** to `.phase5_training_start_epoch` — later used as a freshness gate so the promotion evaluator cannot grade stale artifacts.
6. **Train & evaluate AQI models from the Feature Store:** `baseline_model.py`, `random_forest_model.py`, `sarimax_model.py`, `lstm_model.py`, `compare_validations.py`, `final_test_evaluation.py`.
7. **Train & evaluate multi-metric models:** `train_multimetric_rf.py`, `train_weather_sarimax.py`, `train_multimetric_lstm.py`, `evaluate_rain_classifier_candidate.py`.
8. **Run the validation gate and publish qualifying models:** `phase5_promote_models.py --run-start-epoch-file .phase5_training_start_epoch --apply-registry-writes`. A compatible candidate must beat both the serving incumbent and the naive baseline. The workflow verifies the downloaded artifacts. The Forecast Agent requires the recorded validation decision and matching SHA-256 hashes before serving a new version.
9. **Upload artifacts** — 12 validation/promotion reports via `actions/upload-artifact@v4` with `if-no-files-found: error`.

Training reads from the Feature Store, not from committed CSVs: every training script calls `load_aqi_training_data()` / `load_multimetric_training_data()` in `feature_store_data.py`, which fetches `historical_aqi_features` v1 / `historical_multimetric_features` v1, validates the canonical column list, checks for duplicate and non-monotonic timestamps, asserts the expected row counts (`26,112` total → `20,865` train / `24` purged / `5,223` test) and returns the chronological split. A schema or row-count regression therefore fails the pipeline rather than silently retraining on wrong data.

### 7.4 Drift-Triggered Training Logic

```yaml
drift_triggered_retraining:
  needs: hourly_pipeline
  if: needs.hourly_pipeline.outputs.retrain_triggered == 'true'
  uses: ./.github/workflows/daily_training.yml
  secrets: inherit
```

The Drift Agent sets `retrain_triggered` in shared state; the hourly workflow lifts it into a job output; a dependent job invokes the full training workflow via `workflow_call`. Retraining is therefore **event-driven but still gated by the same promotion rules** as the scheduled daily run.

### 7.5 Model Evaluation and Promotion Decisions

`model_registry_champions.py` defines the initial serving versions, compatible model families, evaluation metrics and score directions. Training and inference use the same registry approval policy. For each metric it calls `should_promote(candidate, incumbent, baseline, direction)` and emits one of:

| Decision code | Meaning |
|---|---|
| `PROMOTE_NEW_VERSION` | Candidate beat both incumbent and baseline, and its family matches the pinned family |
| `RETAIN_EXISTING_CHAMPION` | Candidate did not improve on the incumbent |
| `RETAIN_BASELINE` | Candidate (or incumbent) did not beat Naive persistence |
| `CROSS_FAMILY_WINNER_REQUIRES_FORECAST_AGENT_ADAPTER` | Candidate qualified but is a different family from the pinned one; registry write skipped to avoid creating an unmapped model |
| `REJECTED_STALE_OR_MISSING_ARTIFACTS` | Training outputs older than the recorded run-start epoch, or absent |

**Production gate verification.** Live training approved AQI LSTM v3 with validation RMSE 17.4073, compared with 17.6329 for the previous champion and 25.7781 for persistence. The first smoke run registered v2 but could not attach an approval tag because the Hopsworks tag schema was unavailable. The corrected path stores validation evidence and artifact hashes with the registered model and verified v3 in the live registry. [Successful training and promotion](https://github.com/anwarkhushk/AgentWeather/actions/runs/49527643077) · [Earlier activation failure](https://github.com/anwarkhushk/AgentWeather/actions/runs/49526233476)

### 7.6 GitHub Secrets and Configuration

| Secret / Variable | Where | Required | Purpose |
|---|---|---|---|
| `HOPSWORKS_API_KEY` | Actions secret (both workflows) | **Yes** — validated, fails fast | Feature Store and Model Registry access |
| `OPENWEATHER_API_KEY` | Actions secret (hourly) | **Yes** — validated, fails fast | Live weather ingestion |
| `GROQ_API_KEY` | Actions secret (hourly) | Optional | LLM bulletin; deterministic fallback if absent |
| `GROQ_MODEL` | Env / config | Optional (`llama-3.3-70b-versatile`) | Groq model identifier |
| `AGENTWEATHER_ENABLE_REMOTE_WRITES` | Env | Optional (`false`) | Gate on Feature Group log inserts |
| `AGENTWEATHER_ENABLE_AUTO_RETRAIN` | Env | Optional (`false`) | Keeps retraining in request/schedule mode |

Secrets are read only through `secrets.*` / environment variables and are never echoed; the validation steps print presence only. Locally, `.env` is loaded by `python-dotenv` and is `.gitignore`d, with `.env.example` as the template. Two configuration inconsistencies are worth flagging: `.env.example` lists an `AQICN_TOKEN` that no current script uses (AQI comes from Open-Meteo), and it does **not** list `GROQ_API_KEY`, which the Weather Report Agent does use.

### 7.7 Failure Handling and Workflow Reliability

Reliability is handled by explicit, named mechanisms rather than by hoping steps succeed:

- **Fail-fast secret validation** before any network call.
- **Materialisation-job polling** with a hard 600 s deadline, on both workflows, to avoid concurrent Feature Store writes.
- **Stale-artifact removal** before the live fetch, so a failed previous run cannot leak forward.
- **Per-step output verification** — existence, non-emptiness, row counts and required columns after `fetch_weather.py` and `merge_data.py`.
- **A minimum-rows gate** (`≥ 24`) before agent inference, matching the LSTM sequence requirement.
- **Bounded retry with backoff** on the flakiest source (`fetch_uv.py`: 3 attempts, 15 s / 30 s), which **aborts rather than fabricating UV data**.
- **Strict AQI schema validation** that only trims *trailing* incomplete rows, raises on *internal* missing AQI records, raises on non-finite values, refuses to round fractional `us_aqi` (which `raw_aqi` v2 expects as `bigint`), and re-reads the saved CSV to confirm the integer dtype survived the round-trip.
- **Concurrency groups** with `cancel-in-progress: false`.
- **Non-zero CLI exit codes** from `run_phase4_agents.py` on failure (test 13), so a silent agent failure cannot pass as success.
- **`if-no-files-found: error`** on artifact upload.
- **Graceful LLM degradation** — a missing or failing Groq API never fails the pipeline; it produces a logged deterministic fallback.

---

## 8. Phase 6 — Exploratory Data Analysis

Source: [`phase6/eda/run_eda.py`](phase6/eda/run_eda.py) → [`phase6/eda/EDA_REPORT.md`](phase6/eda/EDA_REPORT.md) and [`phase6/eda/eda_summary.json`](phase6/eda/eda_summary.json). All six CSVs were read **strictly read-only**; no dataset was altered, no missing value silently imputed, no outlier silently removed.

### 8.1 Dataset Sizes and Time Coverage

| Dataset | Rows | Cols | Timestamp Range | Dup. Rows / Timestamps | Missing Hourly Slots | Missing Cells |
|---|---:|---:|---|---:|---:|---:|
| [`historical_aqi.csv`](historical_aqi.csv) | 26,304 | 4 | `2023-01-01 00:00` → `2025-12-31 23:00` | 0 / 0 | 0 | 0 |
| [`historical_weather.csv`](historical_weather.csv) | 26,304 | 7 | `2023-01-01 00:00` → `2025-12-31 23:00` | 0 / 0 | 0 | 0 |
| [`historical_auxiliary_data.csv`](historical_auxiliary_data.csv) | 26,304 | 3 | `2023-01-01 00:00` → `2025-12-31 23:00` | 0 / 0 | 0 | **11,602** |
| [`historical_featured_data.csv`](historical_featured_data.csv) | 26,112 | 30 | `2023-01-08 00:00` → `2025-12-30 23:00` | 0 / 0 | 0 | 0 |
| [`multi_metric_training_data.csv`](multi_metric_training_data.csv) | 20,865 | 21 | `2023-01-08 00:00` → `2025-05-26 08:00` | 0 / 0 | 0 | 0 |
| [`multi_metric_testing_data.csv`](multi_metric_testing_data.csv) | 5,223 | 21 | `2025-05-27 09:00` → `2025-12-30 23:00` | 0 / 0 | 0 | 0 |

All six have strictly monotonic 1-hour increments and zero invalid timestamps.

### 8.2 Missing-Value Patterns

![Missing values overview](phase6/eda/plots/01_missing_values_overview.png)

Five of six datasets are 100% complete. The single gap is `historical_auxiliary_data.csv::precipitation_probability`: **11,602 nulls (44.11%)** of 26,304 rows, with `14,702` non-null. The structure is a **leading archive gap**, not random loss: `11,534` contiguous leading hours are null before the field begins at `2024-04-25 14:00`, plus `68` further nulls through `2024-12-06 19:00`, complete thereafter. §4.7 covers the modelling response; `uv_index` in the same file is complete and is used.

### 8.3 Distributions, Descriptive Statistics and Outliers

![Distributions](phase6/eda/plots/02_distributions_histograms.png)
![Boxplots and outliers](phase6/eda/plots/03_boxplots_outliers.png)

Two independent methods were applied **without removing anything**: Tukey's `1.5 × IQR` rule, and the Iglewicz–Hoaglin modified z-score (`|M_i| > 3.5`). Where more than 50% of values are exactly zero the MAD is 0, so the modified z-score is undefined (`N/A`) and Tukey's `IQR = 0` flags every non-zero value — reported as such rather than hidden.

| Metric (unit) | N | Mean | Std | Min | Median | P95 | Max | Skew | Zero % | Tukey outliers | Mod-Z outliers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| US AQI (index) | 26,304 | 90.92 | 28.80 | 47.0 | 83.0 | 153.0 | 297.0 | +1.69 | 0.00% | 1,697 (6.45%, all `>148.5`) | 1,053 (4.00%) |
| PM2.5 (µg/m³) | 26,304 | 29.54 | 17.48 | 3.8 | 24.9 | 60.5 | 339.0 | +3.41 | 0.00% | 1,519 (5.77%) | 1,263 (4.80%) |
| PM10 (µg/m³) | 26,304 | 63.61 | 38.48 | 3.9 | 54.5 | 131.8 | 497.3 | +2.72 | 0.00% | 1,359 (5.17%) | 1,005 (3.82%) |
| Temperature (°C) | 26,304 | 26.51 | 4.86 | 8.9 | 27.4 | 33.2 | 41.6 | −0.64 | 0.00% | 372 (1.41%: 357 low, 15 high) | 112 (0.43%) |
| Relative humidity (%) | 26,304 | 65.52 | 21.77 | 5.0 | 70.0 | 93.0 | 100.0 | −0.67 | 0.00% | **0** | **0** |
| Pressure MSL (hPa) | 26,304 | 1008.79 | 6.82 | 991.0 | 1009.0 | 1018.7 | 1024.6 | −0.18 | 0.00% | **0** | **0** |
| Wind speed (**km/h**) | 26,304 | 14.78 | 7.21 | 0.0 | 13.6 | 28.2 | 46.6 | +0.64 | 0.004% | 189 (0.72%) | 51 (0.19%) |
| Precipitation (mm) | 26,304 | 0.0274 | 0.3308 | 0.0 | 0.0 | 0.1 | 16.5 | **+26.62** | **93.66%** | 1,669 (6.35%, `IQR=0`) | `N/A` (MAD=0) |
| UV index | 26,304 | 1.71 | 2.37 | 0.0 | 0.05 | 6.75 | 7.85 | +1.12 | 49.16% | **0** | 11,803 (44.87%, unreliable) |
| Precip. probability (%) | 14,702 | 4.46 | 15.15 | 0.0 | 0.0 | 31.95 | 100.0 | +4.37 | 80.53% | 2,862 (19.47%, `IQR=0`) | `N/A` (MAD=0) |

**On outliers.** The AQI/PM upper tails are episodic winter pollution events, not sensor corruption, and are **retained** — they are precisely the events a hazard-forecasting system exists to predict. The UV modified-z count of `44.87%` is explicitly labelled unreliable: the observed MAD is `0.05`, dragged down by `49.16%` nighttime zeros in a mixed day/night distribution, so the statistic is mathematically defined but meaningless as an anomaly count. Among daylight hours only (`uv_index > 0`, `N = 13,374`) UV is well behaved: mean `3.36`, median `3.20`, max `7.85`, **zero** conditional IQR outliers.

> **Unit note (critical):** Open-Meteo's archive returns `wind_speed_10m` in **km/h** (3-year mean `14.78 km/h`, max `46.6 km/h`). The live OpenWeather path supplies **m/s**. See §9.5.

### 8.4 Temporal and Seasonal Behaviour

![Air-quality time series](phase6/eda/plots/04_timeseries_air_quality.png)
![Core weather time series](phase6/eda/plots/05_timeseries_weather_core.png)
![Precipitation, UV and rain probability](phase6/eda/plots/06_timeseries_precip_uv_rainprob.png)

- **AQI** peaks in winter (monthly means `121.7` Jan, `110.9` Nov, `106.0` Dec) and is lowest May–Sep (`71.3`–`86.3`). PM2.5 tracks it closely (Jan `45.5` vs May `20.0 µg/m³`).
- **PM10 diverges from PM2.5**: its highest monthly mean is **July** (`94.4 µg/m³`) alongside elevated winter levels (`68.4` Jan) — consistent with coarse mineral dust in summer, a genuinely different source process from winter fine-particle accumulation.
- **Temperature** follows a smooth annual cycle, `19.2 °C` (Jan) → `30.6 °C` (Jun).
- **Humidity** is high during monsoon inflow (Aug `80.9%`, Sep `78.7%`) and dry in winter (Dec `43.8%`, Jan `49.3%`).
- **Pressure** shows a clean inverse seasonal cycle: `1017.1 hPa` (Jan) → `998.7 hPa` (Jul).
- **Wind speed** peaks in monsoon afternoons (Aug `19.9`, Jun `19.8 km/h`) and weakens in winter (Dec `9.6`, Nov `9.9 km/h`).
- **Precipitation** is overwhelmingly monsoonal: `665.3 mm` of the `721.6 mm` three-year total (`92%`) falls June–September, peaking at `301.4 mm` in August; January totals `2.2 mm`.

### 8.5 Diurnal Patterns

![Seasonal and diurnal patterns](phase6/eda/plots/07_seasonal_diurnal_patterns.png)

24-hour cycles are plotted for AQI, PM2.5, temperature, humidity, rain frequency, UV index and wind speed. UV shows a sharp midday peak with a seasonal maximum in May (`2.25` 24-h mean) versus December (`1.15`); humidity and UV are inversely coupled within the day (`r = −0.4411`, `ρ = −0.5164`). These cycles are why the models carry `hour_sin`/`hour_cos` and `month_sin`/`month_cos` rather than raw integers.

### 8.6 Wind-Direction Circular Analysis

![Circular wind roses](phase6/eda/plots/08_wind_direction_circular_rose.png)

Because `1°` and `360°` are `1°` apart rather than `359°`, linear means and boxplots are invalid. Circular statistics were used instead: `θ̄ = atan2(mean sin θ, mean cos θ) mod 360°`, mean resultant length `R̄ = √(mean sin θ² + mean cos θ²)`, and circular standard deviation `s₀ = √(−2 ln R̄)`.

| Regime (2023–2025) | Hours | Circular Mean | R̄ | Circular SD | Dominant Sectors |
|---|---:|---:|---:|---:|---|
| All seasons | 26,304 | `271.4°` (W) | 0.5119 | 66.3° | W 38.2%, SW 24.4%, NE 12.5%, NW 9.8% |
| Winter (Nov–Feb) | 8,664 | `357.6°` (N) | 0.3597 | 81.9° | **Bimodal:** NE 32.8% & N 16.2% continental vs W 18.4% & NW 10.8% |
| Summer/Monsoon (May–Sep) | 11,016 | `250.1°` (WSW) | 0.8534 | 32.3° | **Highly concentrated:** W 49.7% + SW 38.3% = **88.0%** |

This is the single most important structural finding for modelling wind direction. In monsoon the direction is almost deterministic (`R̄ = 0.85`, circular SD `32.3°`) — an Arabian Sea breeze locked onto W/SW. In winter it is **bimodal** (`R̄ = 0.36`, circular SD `81.9°`), splitting between NE/N continental flow and W/NW sea breeze. A single-mode model cannot represent both regimes well, which explains why no model exceeds vector R² `~0.60` and why the LSTM's strongest attribution feature is `temperature_2m` (§9.4) — temperature is the regime indicator.

### 8.7 Correlations (Training Split Only)

![Correlation heatmaps](phase6/eda/plots/09_correlation_heatmap.png)

Pearson and Spearman correlations were computed **exclusively on the 20,865 training rows**, excluding all `target_*_24h` columns, with wind direction encoded as sin/cos — specifically to prevent test-set leakage into feature-selection reasoning.

| Feature A | Feature B | Pearson r | Spearman ρ | Note |
|---|---|---:|---:|---|
| `us_aqi` | `pm2_5` | +0.7396 | +0.7861 | PM2.5 is a primary AQI component |
| `temperature_2m` | `pressure_msl` | −0.6730 | −0.6934 | Inverse seasonal co-movement |
| `pm2_5` | `pm10` | +0.6362 | +0.6544 | Fine/coarse particulate association |
| `temperature_2m` | `wind_direction_cos` | −0.6130 | −0.5785 | Cool ↔ northerly; warm ↔ SW flow |
| `temperature_2m` | `uv_index` | +0.5398 | +0.5696 | Diurnal and seasonal |
| `pressure_msl` | `wind_speed_10m` | −0.5286 | −0.5374 | Stronger winds at monsoon low pressure |
| `pressure_msl` | `wind_direction_cos` | +0.5190 | +0.5198 | Winter high pressure ↔ northerly |
| `relative_humidity_2m` | `uv_index` | −0.4411 | −0.5164 | Inverse diurnal |
| `us_aqi` | `pressure_msl` | +0.4520 | +0.5123 | AQI episodes in winter high pressure |
| `us_aqi` | `wind_speed_10m` | −0.2912 | −0.3601 | Ventilation effect |
| `precipitation` | all others | `\|r\| ≤ 0.10` | `\|ρ\| ≤ 0.24` | 93.66% zero-inflation |

**Correlation is association, not causation.** The last row is the most consequential: precipitation has essentially no linear or rank relationship with any available feature, which directly explains why linear and tree models struggle on rainfall amount while persistence and thresholded classification behave differently (§5.8).

Note also the strong collinearity cluster (`us_aqi` / `pm2_5` / `pm10` / `aqi_rolling_mean_24h`). This is why Phase 6 reports permutation importance *and* gradient attribution side by side (§9.6): permuting one member of a correlated group understates its true shared contribution.

### 8.8 Train/Test Integrity

![Train/test split integrity](phase6/eda/plots/10_train_test_split_integrity.png)

| Check | Result |
|---|---|
| Training rows / window | 20,865 — `2023-01-08 00:00` → `2025-05-26 08:00` |
| Testing rows / window | 5,223 — `2025-05-27 09:00` → `2025-12-30 23:00` |
| Boundary delta | 25.0 hours |
| Purged hourly rows | 24 |
| Temporal overlap | **0 rows** |
| Row reconciliation | `20,865 + 24 + 5,223 = 26,112` ✓ |
| Rain target positives — train | 389 / 20,865 = **1.86%** |
| Rain target positives — test | 260 / 5,223 = **4.98%** |

Because every target is shifted `+24 h` and the boundary gap exceeds 24 hours, **no training row's target overlaps any test timestamp**. The class-balance shift from `1.86%` to `4.98%` is a genuine, physically-explained distribution shift (the test window contains the 2025 monsoon) and is the correct lens for reading the rain-probability results in §5.9 and the precipitation reversal in §5.10.

### 8.9 Observations Versus Target Columns

The EDA keeps the two strictly apart. **Observations at time `t`**: `us_aqi`, `pm2_5`, `pm10`, `temperature_2m`, `relative_humidity_2m`, `pressure_msl`, `wind_speed_10m`, `wind_direction_10m`, `precipitation`, `uv_index`, `precipitation_probability`. **Targets at `t + 24h`**: `target_aqi_24h` (mean `90.63`, median `82.0`, std `28.68`, 0 nulls) plus the seven multi-metric targets and the binary rain target. Target columns are excluded from all feature-to-feature correlation matrices and summarised separately in `eda_summary.json::target_columns_summary`.

---

## 9. Phase 6 — Model Explainability

Source: [`phase6/explainability/run_explainability.py`](phase6/explainability/run_explainability.py) → [`EXPLAINABILITY_REPORT.md`](phase6/explainability/EXPLAINABILITY_REPORT.md), [`explainability_summary.json`](phase6/explainability/explainability_summary.json), 9 plots and 10 tables.

Every explanation was produced **read-only** from existing Phase 1–5 artifacts with zero retraining, zero artifact modification and zero new package installations, using the already-installed `tensorflow 2.21.0`, `keras 3.12.4`, `scikit-learn 1.7.2`, `statsmodels 0.15.0`, `numpy`, `pandas` and `matplotlib 3.10.9`.

![Model selection and explainability overview](phase6/explainability/plots/01_model_selection_explainability_overview.png)

### 9.1 Method Chosen per Model, and Why

A single explainability method cannot serve a sequence model, a linear model, a tree ensemble and an analytical identity. Each model therefore got the method that is *exact or near-exact for its own structure*:

| Metric / Sub-Target | Selected Model | Explainability Method |
|---|---|---|
| AQI | `aqi_lstm` v1 | TensorFlow **Integrated Gradients** + grouped trajectory permutation importance |
| Temperature | `temperature_sarimax` v2 | **Verified exact linear contributions** + permutation importance |
| Humidity | `humidity_sarimax` v1 | **Verified exact linear contributions** + permutation importance |
| Rain probability | `rain_probability_rf` v1 | **Saabas tree-path attribution** *(explicitly not TreeSHAP)* + PR-AUC permutation |
| Wind direction | `weather_multimetric_lstm` v1 | **Integrated Gradients** on `sin`/`cos` heads + circular angular sensitivity |
| Precipitation (mm), UV, Wind speed | Naive 24-h persistence | **Exact analytical identity attribution** (100% lag-0) |

### 9.2 Numerical Verification

Explanations were validated numerically before being reported, so the attributions are not merely plausible but checked against the models' own outputs:

| Model | Verification | Observed | Status |
|---|---|---:|---|
| AQI LSTM | max diff vs saved `lstm_test_predictions.csv` (5,223 sequences) | `1.14e-05` US AQI | exact match |
| AQI LSTM | global IG (`N=250`, `m=50`) mean / max completeness error | `0.0311` / `0.1529` US AQI | `<0.2%` of baseline |
| Temperature SARIMAX | max `\|get_forecast − linear_formula\|` (5,223 rows) | `7.11e-15` °C | machine precision |
| Humidity SARIMAX | max `\|get_forecast − linear_formula\|` (5,223 rows) | `1.42e-14` % | machine precision |
| Rain RF | Saabas max `\|pred_diff\|` / completeness error (`N=1,000`) | `1.11e-16` / `4.44e-16` | machine precision |
| Rain RF | test PR-AUC parity vs `rain_classifier_monsoon_candidate.json` | `0.150595` | exact match |
| Wind-direction LSTM | global IG (`N=200`, `m=50`) mean completeness error, sin / cos | `0.0022` / `0.0016` | `<0.3%` of unit circle |
| All 5 ML models | live Phase 4 `shared_state.json` prediction parity | `0.0` to `3.8e-05` | exact match |
| All outputs | recursive NaN/Inf audit across JSON and CSVs | **0** non-finite values | passed |

Every local artifact also matched its `registry_artifacts/` copy **byte-for-byte by MD5**, and the explanations reproduced the latest Phase 4 live forecasts (`2026-11-25 23:00 → 2026-11-26 23:00`) within `max |diff| ≤ 3.8e-5`. This chain means the explanations describe *the models actually being served*, not a re-trained approximation.

### 9.3 AQI LSTM — Integrated Gradients

![AQI LSTM global and temporal](phase6/explainability/plots/02_aqi_lstm_global_and_temporal.png)
![AQI LSTM local explanations](phase6/explainability/plots/03_aqi_lstm_local_explanations.png)

Tables: [`global_importance_aqi_lstm.csv`](phase6/explainability/tables/global_importance_aqi_lstm.csv), [`lstm_temporal_lag_aqi.csv`](phase6/explainability/tables/lstm_temporal_lag_aqi.csv).

**Global importance** (`N=1,500` grouped trajectory permutation, 5 repeats; `N=250` IG):

1. **`pm2_5` dominates both methods** — `+10.73 ± 0.22` US AQI ΔRMSE when permuted; mean `|24h net IG| = 14.62`.
2. Secondary tier: `aqi_rolling_mean_24h` (`+1.56 ± 0.09` ΔRMSE; IG `3.73`), `relative_humidity_2m` (`+1.44 ± 0.08`; IG `3.27`), `temperature_2m` (`+1.05 ± 0.10`; IG `2.77`).
3. `pm10` (`+0.65` ΔRMSE; IG `5.38`) and `us_aqi` (`+0.51` ΔRMSE; IG `6.45`) show **larger IG than permutation ΔRMSE** — the collinearity signature: permuting one of `us_aqi`/`pm2_5`/`pm10`/`aqi_rolling_mean_24h` alone lets the LSTM compensate through the others.
4. `aqi_lag_24` adds almost nothing once the full 24-hour trajectory is present (`−0.09` ΔRMSE; IG `0.74`).

**Temporal lag attribution.** Importance rises smoothly toward the forecast origin: the **most recent 6 hours (`t-5h`→`t-0h`) carry `36.37%`** of total stepwise `|IG|`, peaking at `t-1h` (`6.90%`) and `t-2h` (`6.84%`), while the earliest 12 hours (`t-23h`→`t-12h`) contribute `34.25%`. The model is recency-weighted but still uses the full week-scale context it is given.

**Local explanations** (baseline `89.05` US AQI):
- *Test peak AQI* (`2025-11-01 23:00`, predicted `143.02`, actual `151.0`): driven by elevated `pm2_5` (`89.9 µg/m³`, IG `+84.03`) and `aqi_rolling_mean_24h` (`+16.07`), partially offset by `us_aqi` (`−27.58`) and `wind_speed_10m` (`−17.85`).
- *Latest Phase 4 live forecast* (`2026-11-25 23:00`, predicted `85.92`): `wind_speed_10m` (`obs 3.77 m/s`, IG `−10.95`) and `us_aqi` (`−10.44`) pull down; `pm10` (`+10.07`) and `pm2_5` (`+8.00`) push up. **The wind-speed contribution here is distorted by the unit inconsistency in §9.5.**

### 9.4 Temperature and Humidity SARIMAX — Exact Linear Contributions

![SARIMAX global](phase6/explainability/plots/04_sarimax_temperature_humidity_global.png)
![SARIMAX local waterfalls](phase6/explainability/plots/05_sarimax_local_waterfalls.png)

Tables: [`global_importance_temperature_sarimax.csv`](phase6/explainability/tables/global_importance_temperature_sarimax.csv), [`global_importance_humidity_sarimax.csv`](phase6/explainability/tables/global_importance_humidity_sarimax.csv).

Because both artifacts are `order=(0,0,0)`, `seasonal_order=(0,0,0,0)`, `trend="c"` over 12 standardised exogenous features, **every prediction decomposes exactly** — no approximation, no sampling:

$$\hat{y}(x) = \phi_0 + \sum_{j=1}^{12} (\sigma_y \beta_j)\, z_j$$

where `φ₀` equals the training mean (`26.36 °C` for temperature; `65.56%` for humidity) and `z_j` is the standardised feature. Verified against `get_forecast` to `≤ 1.42e-14`. This is the strongest explainability guarantee in the project: for these two metrics the explanation *is* the model.

**Temperature drivers.** `temperature_2m` dominates (`+4.37 °C` per `+1 SD`, i.e. `+0.880 °C` per `+1 °C`; mean `|contribution| = 3.02 °C`; permutation ΔRMSE `+4.13 ± 0.03 °C`). Secondary refinement comes from seasonal/diurnal terms (`month_cos` `−0.42 °C/SD`, `hour_sin` `−0.26 °C/SD`), `relative_humidity_2m` (`+0.27 °C/SD`) and `uv_index` (`+0.27 °C/SD`).
- *Local peak* (`2025-09-29 14:00`, predicted `38.88 °C`, actual `35.60 °C`): `temperature_2m = 40.2 °C` (`z = +2.79`) contributes `+12.19 °C` above baseline.
- *Latest live* (`2026-11-25 23:00`, predicted `24.67 °C`): `temperature_2m` (`−1.38 °C`) and November `month_cos` (`−0.53 °C`) pull below baseline, slightly offset by `wind_speed_10m` (`+0.32 °C` from `z = −1.60`).

**Humidity drivers.** `relative_humidity_2m` dominates (`+13.69%` per `+1 SD`; mean `|contribution| = 11.49%`; permutation ΔRMSE `+12.27 ± 0.13%`), then `month_cos` (`−2.62%/SD`), `hour_sin` (`+2.23%/SD`), `hour_cos` (`+2.21%/SD`) and `uv_index` (`−1.94%/SD`).
- *Local peak* (`2025-08-21 02:00`, predicted `99.91%`, actual `98.0%`): observed humidity `97%` (`+19.87%`) plus heavy rain (`12.8 mm`, `z = +57.6`, `+4.92%`) push the forecast to saturation. **Note that `z = +57.6`** — a 57-standard-deviation input — is itself a direct artifact of the `93.66%` zero-inflation of precipitation (§8.3); standardisation is a poor transform for such a variable.
- *Latest live* (predicted `64.57%`): winter `month_cos` (`−3.29%`) and observed humidity `63%` (`−1.59%`) nearly cancel late-night `hour_cos` (`+3.02%`) and zero UV (`+1.40%`).

### 9.5 Rain Probability Random Forest — Saabas Tree-Path Attribution

![Rain RF global and local](phase6/explainability/plots/06_rain_rf_global_and_local.png)

Table: [`global_importance_rain_probability_rf.csv`](phase6/explainability/tables/global_importance_rain_probability_rf.csv).

> **Method labelling — stated explicitly.** Local and global path decompositions use **Saabas tree-path attribution** across all `150` trees (max completeness error `4.44e-16`). This is an **exact single-path additive decomposition and NOT exact coalition-averaged TreeSHAP.** The two can rank correlated features differently when splits on correlated variables appear at different tree depths, which is precisely why Saabas is paired with PR-AUC permutation importance here rather than reported alone.

Because the classifier was trained with `class_weight="balanced_subsample"`, the root baseline probability across trees is `0.500`, **not** the raw `~1.86%` training prevalence — so local attributions are deviations from `0.5`, not from the base rate.

**Global drivers.** By test PR-AUC permutation importance (`N=5,223` test rows, `260` positives = `4.98%`, 5 repeats): `wind_direction_cos` (`+0.0326 ± 0.0031`), `pressure_msl` (`+0.0278 ± 0.0128`), `precipitation` (`+0.0162 ± 0.0025`), `wind_direction_10m` (`+0.0150 ± 0.0033`), `wind_direction_sin` (`+0.0098 ± 0.0022`). By mean `|Saabas attribution|` (`N=1,000`) and Gini MDI: `pressure_msl` ranks **#1** (`0.1067` prob; Gini `0.1622`), then `month_cos` (`0.0740`), `wind_speed_10m` (`0.0706`), `precipitation` (`0.0646`), `month_sin` (`0.0524`).

The two rankings disagree on the top feature (`wind_direction_cos` vs `pressure_msl`) — reported as a disagreement rather than resolved by preference. Both agree on the substantive story: **low monsoon pressure, coastal wind regime, seasonal phase and active rain govern the model's rain probabilities.**

**Local explanations** (root baseline `0.500`):
- *Latest Phase 4 live* (`2026-11-25 23:00`, predicted `0.0065` = `0.65%`, below both the `0.05` and `0.15` thresholds): high winter pressure (`1016 hPa`, `−0.1121`), November `month_cos` (`−0.1039`), cool temperature (`24.77 °C`, `−0.0829`) and dry conditions suppress probability below 1%.
- *Highest-probability monsoon event* (`2025-08-18 08:00`, predicted `0.5751` = `57.51%`, actual `1`): low monsoon pressure (`1000.7 hPa`, `+0.1139`), `wind_direction_cos` (`+0.0740`) and August seasonality (`month_sin` `+0.0731`, `month_cos` `+0.0626`, `month` `+0.0510`) push well above both thresholds **despite `0 mm` rain at the forecast origin** (`−0.0817`) — i.e. the model is using synoptic context, not simple persistence.

### 9.6 Wind Direction LSTM — Integrated Gradients and Circular Sensitivity

![Wind-direction LSTM global and temporal](phase6/explainability/plots/07_wind_direction_lstm_global_and_temporal.png)
![Wind-direction LSTM local explanations](phase6/explainability/plots/08_wind_direction_lstm_local_explanations.png)

Tables: [`global_importance_wind_direction_lstm.csv`](phase6/explainability/tables/global_importance_wind_direction_lstm.csv), [`lstm_temporal_lag_wind_direction.csv`](phase6/explainability/tables/lstm_temporal_lag_wind_direction.csv).

Two complementary measures were used (`N=1,200` grouped trajectory permutation, 5 repeats; global IG `N=200`), and they deliberately answer different questions — **accuracy degradation** versus **model sensitivity**:

- **`wind_direction_cos` causes the largest accuracy degradation** when permuted: `+9.91° ± 0.44°` Δ circular MAE, `+0.0835` Δ vector RMSE, `17.73°` mean angular shift, IG vector magnitude `0.185`.
- **`temperature_2m` causes the largest model sensitivity / angular shift**: `18.72° ± 0.42°` mean shift, `+2.37°` Δ circular MAE, IG vector magnitude `0.288` (`sin 0.206`, `cos 0.171`). This directly corroborates the EDA's bimodal regime finding (§8.6): the model has learned to associate **warm monsoon regimes with W/SW Arabian Sea flow and cool winter regimes with N/NE continental flow**, using temperature as the regime indicator.
- `pressure_msl` (`9.60°` shift), `month_cos` (`9.56°`) and `uv_index` (`8.22°` shift, `+2.08°` Δ circular MAE) capture synoptic and diurnal sea-breeze transitions.

**Temporal lag attribution** is even more recency-weighted than AQI: the **last 6 hours (`t-5h`→`t-0h`) carry `44.51%`** of total stepwise vector IG (peaking at `t-2h` `7.96%`, `t-3h` `7.74%`, `t-1h` `7.72%`), while the earliest 12 hours contribute `25.61%`.

**Local explanations** (baseline `269.8°` W):
- *Summer monsoon SW* (`2025-08-02 13:00`, predicted `240.0°` WSW, actual `235.0°` SW): low `pressure_msl` (`sin +0.077`, `cos −0.126`), `month_sin` (`sin −0.117`) and `wind_direction_cos` steer the westerly baseline toward WSW/SW.
- *Winter continental NE* (`2025-12-23 09:00`, predicted `45.0°` NE, actual `48.0°` NE): cool `temperature_2m` (`sin +0.848`, `cos +0.477`) and December `month` (`sin +0.415`, `cos +0.132`) rotate the vector cleanly into the NE quadrant.
- *Latest live* (`2026-11-25 23:00`, predicted `339.5°` NNW): November `month`/`month_cos` push toward the northerly winter regime, while `wind_speed_10m` (`3.77 m/s` unscaled) exerts the **#2** vector attribution (`cos −0.266`, `sin −0.116`) — again distorted by the unit issue below.

### 9.7 Naive Persistence — Exact Identity Attribution

![Naive persistence baselines](phase6/explainability/plots/09_naive_persistence_baselines.png)

Table: [`naive_baseline_transparency.csv`](phase6/explainability/tables/naive_baseline_transparency.csv).

The three baseline sub-targets were **not** left unexplained. The forecast function `ŷ(t+24h) = max(0, x(t))` assigns **100.0% attribution to the single lag-0 observation `x(t)`** and **0.0% to every other feature and earlier lag**, with completeness error exactly `0.0`.

| Metric | Formula | Validation RMSE (selected) | Non-selected comparison |
|---|---|---:|---|
| Precipitation (mm) | `max(0, precipitation(t))` | `0.0037919` | `precipitation_sarimax` v1 |
| UV index | `max(0, uv_index(t))` | `0.1203279` | `uv_sarimax` v1 |
| Wind speed | `max(0, wind_speed_10m(t))` | `3.4591131` | `wind_speed_sarimax` v1 |

Validation justification restated: **precipitation** Naive `0.0038` vs SARIMAX `0.0267`, LSTM `0.0310`, RF `0.0460`; **UV** Naive `0.1203` (R² `0.9974`) vs SARIMAX `0.1781`, RF `0.2293`, LSTM `0.4663`; **wind speed** Naive `3.4591` vs SARIMAX `4.0622`, RF `5.3522`, LSTM `5.4648`. The registered comparison models are **not** used for the selected forecasts.

### 9.8 Documented Limitations of the Explainability Layer

1. **Wind-speed unit inconsistency — disclosed explicitly.** The historical Open-Meteo archive records `wind_speed_10m` in **km/h** (test-window `min 0.60`, `median 10.80`, `mean 11.08`, `max 26.80`; 3-year mean `14.78 km/h`), while live OpenWeather data in `merged_data.csv` records `wind_speed` in **m/s** (`min 0.74`, `median 3.80`, `mean 3.74`, `max 5.88`) — roughly `3.6×` smaller. `phase4/feature_adapter.py` maps `"wind_speed" → "wind_speed_10m"` **without a `× 3.6` conversion**. Consequently: the Naive wind-speed forecast (`3.77 m/s`) is internally consistent with Phase 4's own `m/s` label, but **all five ML models, trained on km/h, receive live wind speeds about `3.6×` below their training scale** (`z = −1.60 SD` at `3.77 m/s`). The local explanations expose the distortion concretely — `−10.95` US AQI in the AQI LSTM, `+0.32 °C` in the temperature SARIMAX, and the `#2` vector attribution in the wind-direction LSTM. **No Phase 4 file was modified in Phase 6**; this is logged as an actionable maintenance finding (§12, §13).
2. **Saabas is not exact TreeSHAP.** As stated in §9.5. The `shap` and `lime` packages are **not installed** in the project environment, and none were installed for Phase 6 — so **no SHAP or LIME results exist anywhere in this project**, and none are claimed.
3. **Collinearity attenuates permutation importance.** Permuting `us_aqi` alone while `pm2_5` and `aqi_rolling_mean_24h` remain intact understates the shared signal. Both permutation and gradient/path perspectives are therefore reported side by side rather than one being presented as the truth.
4. **Integrated Gradients carries an integration residual.** IG uses the standardised zero tensor (training mean across all 24 lags) as its reference baseline, with `m=50` (global) / `m=60` (local) trapezoidal steps, leaving small finite-integration residuals (`0.031` AQI; `0.002` sin/cos). Attributions are relative to that baseline, not absolute.
5. **Rain-probability imbalance and threshold trade-off.** Test positives are `4.98%` (`260/5,223`). Probability calibration (PR-AUC, RMSE) favours RF, while thresholded F1 (`0.3002` at `0.15` vs Naive `0.3057`) remains close, so dashboards present continuous probability alongside **both** thresholds.
6. **Attribution is not causation.** Every number in this section measures how an already-trained model's predictions respond to its inputs — statistical reliance and sensitivity. Because atmospheric and air-quality variables are strongly correlated (`us_aqi` with `pm2_5`; `temperature_2m` with `pressure_msl` and the seasonal encodings), **these attributions must not be read as physical or meteorological causation.**

### 9.9 A Note on Reconciling Two Naive Test RMSE Figures

The Phase 3 artifact `final_aligned_test_comparison.csv` and the Phase 6 table `naive_baseline_transparency.csv` report slightly different Naive test RMSEs. Both are correct; they differ only in row alignment, which was verified directly:

| Metric | Phase 6 (all 5,223 test rows) | Phase 3 (LSTM-aligned 5,200 rows) |
|---|---:|---:|
| Precipitation | `0.813408` | `0.815205` |
| UV | `0.589880` | `0.591171` |
| Wind speed | `3.527720` | `3.522832` |

Phase 3's aligned comparison drops the first 23 test rows so that all four families — including the LSTMs, which need 24 steps of context — are scored on an identical row set. Phase 6 recomputed the analytical baselines over the full test set. The gap is `< 0.3%` in every case and changes no conclusion; §5.10 uses the Phase 3 aligned figures for cross-family comparison, and §9.7 uses the Phase 6 figures for baseline transparency.

---

## 10. Phase 6 — Monitoring and Analytics Dashboard

Source: [`phase6/dashboard/`](phase6/dashboard/) — see [`dashboard/README.md`](phase6/dashboard/README.md).

### 10.1 Technology Stack

| Component | Technology |
|---|---|
| Framework | Streamlit `≥1.49,<2.0` |
| Charts | Plotly `≥5.22,<6.0` |
| Data handling | pandas `≥2.1,<3.0`, NumPy `≥1.26,<3.0` |
| Images | Pillow `≥10,<12` |
| Theme | `.streamlit/config.toml` — dark base, primary `#22D3EE`, background `#070D19`, Inter / JetBrains Mono |

Dependencies are **isolated** in `phase6/dashboard/requirements.txt`; the root `requirements.txt` and `requirements-ci.txt` are deliberately untouched, because the pipeline environment does not bundle Streamlit or Plotly.

### 10.2 Application Architecture

The following line counts describe the original dashboard snapshot, before the live-observation fix. Updated line counts have not been measured.

| Module | Lines | Responsibility |
|---|---:|---|
| `app.py` | 207 | Streamlit entrypoint, sidebar navigation, tiered caching, section routing with an exception guard |
| `data_loader.py` | 523 | Read-only repository loaders with graceful missing/empty-file handling |
| `charts.py` | 696 | Dark-themed Plotly builders — forecast outlook, polar wind compass, time series, explainability bars/heatmaps, dual-threshold drift charts |
| `sections.py` | 1,460 | The six section renderers |
| `styles.py` | 684 | Scoped dark-theme CSS, SVG/CSS brand mark, metric strips, LangGraph pipeline flow strip, briefing cards |
| **Total** | **3,570** | |

All paths resolve portably from the repository root via `Path(__file__).resolve().parents[2]` — no absolute machine paths. Section rendering is wrapped in a guard that reports a readable message rather than crashing the app on a data or display error.

### 10.3 The Six Sections

**1. Overview** — Latest 24-hour forecast KPI cards for all six metrics / eight sub-targets; interactive multi-metric comparison; polar wind compass; active hazard alert status; and a news-style weather report card. When an hourly run skipped regeneration (`SKIPPED_HOURLY_NO_NEW_ALERT` leaves `weather_report = ""`), Overview surfaces the most recent recorded `weather_report_agent` response from `agent_call_log.jsonl` **with an explicit provenance label rather than fabricating a report**.

**2. Forecast Analytics** — Per-metric time series of recent observations (Hopsworks `weather_features` v2, with `merged_data.csv` fallback) plus the 24-hour forecast horizon; a toggleable holdout historical archive overlay (May–Dec 2025); the validation model comparison table; **explicit separation of Precipitation (mm) from Rain Probability (%)**; and transparent Naive 24-hour persistence callouts wherever a baseline is the selected model.

**3. Explainability** — Reuses all precomputed Phase 6 explainability outputs: model provenance, AQI LSTM Integrated Gradients and the 24-hour temporal lag heatmap, exact SARIMAX linear contributions for temperature and humidity, rain-probability **Saabas tree-path attribution explicitly labelled as NOT exact TreeSHAP** alongside PR-AUC permutation importance, wind-direction `sin`/`cos` Integrated Gradients with circular angular sensitivity, and Naive persistence transparency.

**4. EDA** — Reuses the Phase 6 EDA statistics and displays **all ten** precomputed plots: missing values (including the `precipitation_probability` 44.11% leading-null pattern), distributions and outliers, 2023–2025 time series, seasonality and diurnal cycles, circular wind roses, training-only correlations, and the 24-hour purged train/test split integrity.

**5. Agent Activity** — Read-only view of the Phase 4 operational logs (`shared_state.json`, `forecast_ledger.jsonl`, `agent_call_log.jsonl`, `agent_failure_log.jsonl`): LangGraph node statuses, active alerts, prompt/response inspection for LLM calls **and deterministic fallbacks**, and a filterable forecast ledger history.

**6. Drift Monitoring** — Read-only telemetry from `drift_log.jsonl` and `shared_state.json`, **clearly separating recorded drift events (`drift_detected == True`) from evaluated non-triggered checks**, visualising both the KS statistic (threshold `0.35`) and mean `|z-score shift|` (threshold `2.50`), and distinguishing `score = null` (`insufficient_observations` awaiting verified 24-hour actuals) from a genuine `0.0`.

### 10.4 Read-Only Data Integration

| Source | Role | Degradation behaviour |
|---|---|---|
| `phase4_storage/shared_state.json` | Latest forecast snapshot, alerts, node statuses, drift flags | Falls back to newest ledger run, or a clean empty state |
| `phase4_storage/forecast_ledger.jsonl` | Historical forecast log | Empty-state notice |
| `phase4_storage/agent_call_log.jsonl`, `agent_failure_log.jsonl` | LLM calls, fallbacks, latency, errors | Empty-state notice |
| `phase4_storage/drift_log.jsonl` | Data- and model-drift checks | Empty-state notice |
| Hopsworks `weather_features` v2 | Latest available rolling 168-hour observation window | Automatic CSV fallback on remote failure or missing required fields |
| `merged_data.csv` | Local observation snapshot | Source and fallback status displayed; stale history suppressed |
| `multi_metric_testing_data.csv`, `testing_data.csv`, `historical_auxiliary_data.csv` | Optional historical holdout context | Optional; chart skipped with an info notice |
| `multimetric_results/final_model_selection.json`, `promotion_review.json`, `final_validation_comparison.csv` | Authoritative selection and validation scores | Falls back to ledger entry metadata |
| `phase6/explainability/` (summary JSON, tables, plots) | Precomputed explainability | Section-level notice |
| `phase6/eda/` (summary JSON, 10 plots) | Precomputed EDA | Section-level notice |

The dashboard reads Hopsworks observations without writing to the Feature Store or Model Registry. It triggers **no model inference, drift check, LLM call or retraining**. Remote observations require `HOPSWORKS_API_KEY` and `HOPSWORKS_PROJECT`; local fallback remains available without credentials.

The observation loader validates required AQI and weather fields, sorts and deduplicates records, and normalises UTC timestamps to timezone-naive Asia/Karachi local time. The chart uses forecast metadata `current_observed_value` (or `current_observed_degrees` for wind direction) as the forecast-origin anchor. An aligned local observation may be used only within two hours of the origin; observation history more than 48 hours stale is suppressed. The selected observation source and fallback status are exposed in the UI. These changes were confined to `phase6/dashboard/` in commit `491fc57d`.

### 10.5 Caching Strategy

Tiered TTLs, so mutable logs are never cached indefinitely while static artifacts are not re-read on every interaction:

| Tier | TTL | Contents |
|---|---:|---|
| Operational | **30 s** | `phase4_storage/*`, observation loaders — plus a sidebar **Refresh Operational Data** button |
| Model selection metadata | 60 s | `multimetric_results/*` selection and validation artifacts |
| Static / precomputed | **300 s** | `phase6/eda/`, `phase6/explainability/`, historical holdout CSVs |

### 10.6 UI Design

A restrained commercial dark theme, defined at script level in `phase6/dashboard/.streamlit/config.toml` so that **the repository root is not modified**: dark base, cyan primary (`#22D3EE`), deep navy background (`#070D19`), Inter for body and headings, JetBrains Mono for code, `10 px` base radius, bordered widgets and sidebar, and a 7-colour categorical chart palette. `styles.py` adds scoped CSS, an SVG/CSS brand mark, hairline metric strips, a LangGraph pipeline flow strip and briefing-card helpers. A deliberate formatting rule distinguishes **genuine zeros** (`0.00 mm` on a dry hour, `0.00` night UV) from **missing values** (`model_drift score: null`), which are labelled `Unavailable` — so a reader never mistakes "no data" for "zero".

### 10.7 Local Execution

Because the pipeline environment does not bundle Streamlit or Plotly, use a dedicated dashboard virtual environment:

```bash
python3 -m venv .venv-dashboard
source .venv-dashboard/bin/activate
pip install -r phase6/dashboard/requirements.txt
streamlit run phase6/dashboard/app.py
```

Credentials are optional for local fallback mode; configure Hopsworks credentials securely for remote observations.

### 10.8 Public Deployment — Streamlit Community Cloud

The Streamlit Community Cloud deployment was opened on 15 December 2026 PKT. Overview, Forecast Analytics, Agent Activity, EDA, Explainability and Drift Monitoring rendered. The dashboard showed the same Hopsworks run as Actions, `run_20261214T190233Z_21ef4724`, with a +24h target of 15 December at 23:00 PKT. [Public dashboard](https://agentweather.streamlit.app/)

Deployment configuration:

- Repository: `anwarkhushk/AgentWeather`; branch: `main`.
- Main file: `phase6/dashboard/app.py`; isolated dependencies: `phase6/dashboard/requirements.txt`.
- Streamlit app secrets: `HOPSWORKS_API_KEY` and `HOPSWORKS_PROJECT`, configured by the project owner. Secret values are not included in this report.
- Optional historical CSVs may be absent; the dashboard handles missing optional artifacts gracefully.

### 10.9 Screenshots

**No dashboard screenshots are included in this report, because none exist in the repository.** `phase6/dashboard/` contains only `app.py`, `charts.py`, `data_loader.py`, `sections.py`, `styles.py`, `README.md`, `requirements.txt` and `.streamlit/config.toml` — no image files. Dashboard functionality is therefore described above from the implementation itself rather than illustrated. Screenshots of the deployed dashboard should be captured and added before submission.

### 10.10 Dashboard Limitations

1. **Read-only monitoring** of remote observations and stored files and logs — it never invokes inference or training.
2. **Hourly weather-report behaviour** — on skipped hourly runs it surfaces the last recorded bulletin with a provenance label rather than generating one.
3. **Wind-speed unit difference is labelled, not corrected** — live `m/s` (mean `3.74`) versus historical `km/h` (test mean `11.08`) are explicitly labelled on all views and noted in Drift Monitoring and Explainability.
4. **Rain-probability attribution method** is Saabas tree-path, not TreeSHAP, and is labelled as such in the UI.
5. **Data freshness differs by source.** In active sessions, live views refresh approximately every two minutes and show the most recently published Hopsworks records. The archive, precomputed explanations and local CSV fallback are snapshots.

---

## 11. Model and Agent Performance Evaluation

This section consolidates results under three strictly separated headings, because conflating them is the easiest way to overstate a system like this one.

| Evidence class | What it means here |
|---|---|
| **(A) Offline validation metrics** | Computed on the chronological validation split inside the training data. **These are the only metrics selection was based on.** |
| **(B) Offline held-out test metrics** | Computed once on the never-selected-on test split. Unbiased, but a single period. |
| **(C) Recorded operational observations** | What the Phase 4 logs actually show across 8 local runs. Counts and statuses, **not** accuracy. |
| **(D) Unmeasured / design intent** | Capabilities implemented but never quantified. No numbers are invented for these. |

### 11.1 (A) and (B) — Forecast Performance Summary

Selection metric is RMSE (vector RMSE for wind direction; PR-AUC / probability RMSE for rain probability).

| Metric | Selected Model | **(A) Validation RMSE** | **(B) Test RMSE** | **(B) Test R²** |
|---|---|---:|---:|---:|
| AQI | LSTM | 17.6329 | 14.3447 | 0.5543 |
| Temperature | SARIMAX | 1.1174 | 1.0411 | 0.9368 |
| Humidity | SARIMAX | 13.9065 | 10.2270 | 0.7787 |
| Precipitation (mm) | Naive persistence | 0.003792 | 0.8152 | −0.8749 |
| Rain probability | Random Forest | 0.2148 *(PR-AUC 0.2083)* | 0.2156 *(PR-AUC 0.1506)* | 0.0173 |
| UV index | Naive persistence | 0.12033 | 0.5912 | 0.9356 |
| Wind speed | Naive persistence | 3.4591 | 3.5228 | 0.4183 |
| Wind direction | Multi-target LSTM | 0.4228 *(vector)* | 0.4196 *(vector)* | 0.5446 |

Wind direction in interpretable units: selected LSTM **circular MAE `28.50°`** on the aligned test set.

**Honest reading of this table.** Three metrics are genuinely well forecast at 24 hours: **temperature** (test R² `0.937`, MAE `0.70 °C`), **UV** (R² `0.936`) and **humidity** (R² `0.779`). **AQI** is moderately forecast (R² `0.554`, MAE `10.0` US AQI on a mean of `~91`). **Wind direction** reaches R² `0.545` / `28.5°` circular MAE — usable for sector guidance, not for precise direction. **Wind speed** (R² `0.418`), **precipitation amount** (R² `−0.875` for the selected baseline) and **rain probability** (test PR-AUC `0.151`, F1 `0.217`) are weak, and the report does not present them otherwise.

### 11.2 (A)/(B) Baseline Comparisons — Where ML Actually Helped

| Metric | Naive RMSE | Selected RMSE | Verdict |
|---|---:|---:|---|
| AQI (validation) | 25.7781 | **17.6329** (LSTM) | ML gain **−31.6%** |
| AQI (test) | 19.8503 | **14.3447** (LSTM) | ML gain **−27.7%**; RF was better still (`13.6621`) |
| Temperature (validation) | 1.1920 | **1.1174** (SARIMAX) | ML gain −6.3% |
| Humidity (validation) | 14.8586 | **13.9065** (SARIMAX) | ML gain −6.4% |
| Wind direction (validation, vector) | 0.5119 | **0.4228** (LSTM) | ML gain −17.4% |
| Rain probability (validation PR-AUC) | 0.1304 | **0.2083** (RF) | ML gain **+59.7%** ranking quality |
| Precipitation (validation) | **0.003792** | — | **Baseline retained** |
| UV (validation) | **0.12033** | — | **Baseline retained** |
| Wind speed (validation) | **3.4591** | — | **Baseline retained** |

So machine learning delivered a clear, material improvement on **AQI** (`~30%` RMSE reduction) and on **rain-probability ranking** (`~60%` PR-AUC gain), a modest improvement on **temperature, humidity and wind direction** (`6–17%`), and **no improvement at all** on precipitation amount, UV and wind speed. **Five of eight sub-targets use a trained model; three use a baseline.** That is the accurate characterisation of this system.

### 11.3 (C) Recorded Operational Activity — 8 Runs

Observed from `phase4_storage/` (local runs, `2026-11-25T20:49Z` → `2026-11-26T18:28Z`):

| Observation | Recorded value |
|---|---|
| Distinct `run_id`s in the forecast ledger | **8** |
| Forecast ledger entries | **64** (`8 runs × 8 metrics`, complete — no run produced a partial forecast set) |
| Metrics per run | 8 / 8 for every run |
| Models exercised | `aqi_lstm` ×8, `temperature_sarimax` ×8, `humidity_sarimax` ×8, `rain_probability_rf` ×8, `weather_multimetric_lstm` ×8, `naive_baseline_24h` ×24 |
| Node statuses (latest run) | `forecast_agent: SUCCESS`, `alert_agent: SUCCESS`, `drift_agent: SUCCESS`, `weather_report_agent: SKIPPED_HOURLY_NO_NEW_ALERT` |
| Weather Report Agent invocations | **4 of 8 runs** (the conditional edge skipped it on the other 4 hourly, alert-free runs) |
| Alerts recorded in latest shared state | **0** (`alerts: []`, `new_alerts_triggered: false`) |
| Drift log entries | **136** (`72` data drift + `64` model drift) |
| `drift_detected == true` | **0 of 136** |
| `retrain_triggered` | `false` |

Latest recorded forecast set (`feature_timestamp 2026-11-25T23:00`, `target_timestamp 2026-11-26T23:00`): AQI `85.92` US AQI; temperature `24.67 °C`; humidity `64.57%`; precipitation `0.0 mm`; rain probability `0.0065` (`0.65%`); UV `0.0`; wind speed `3.77 m/s`; wind direction `339.51°` (NNW).

**Two important operational caveats about this sample.** First, **all 8 runs share the same `feature_timestamp` (`2026-11-25T23:00`)** and therefore produced **identical forecast values**. The local `merged_data.csv` window did not advance between runs, so these 8 runs demonstrate *pipeline reliability and logging*, **not** 8 independent forecasts. Second, **8 runs over ~22 hours is a very small operational sample**; no reliability or uptime claim can be made from it.

### 11.4 Alert quality against independent station observations

The audit applied the existing hazard rules to independent observations at Karachi's OPKC airport station. Each target hour and metric counted once, regardless of the number of audience messages. Station labels indicate a threshold crossing at that location and hour. They do not represent a city-wide official advisory. Wind speeds were converted from knots to m/s and wind direction used the measured speed and sector together. [Iowa Environmental Mesonet ASOS/AWOS/METAR archive](https://mesonet.agron.iastate.edu/request/download.phtml)

**Historical holdout.** The 2025 chronological weather holdout yielded 5,200 eligible target hours and 5,166 exact UTC station matches, with metric-specific exclusions for missing or unsuitable observations. The audit used the existing SARIMAX temperature and humidity artifacts, the archived LSTM wind-direction predictions aligned to their original holdout rows, and the wind-speed persistence baseline converted from km/h. These retrospective forecasts cover matched station hours from 29 May to 30 December 2025 UTC.

| Hazard | Matched metric-hours | TP | FP | FN | TN | Precision | Recall | False-alarm rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Temperature | 5,154 | 49 | 13 | 196 | 4,896 | 79.03% | 20.00% | 0.26% |
| Humidity | 5,154 | 172 | 842 | 495 | 3,645 | 16.96% | 25.79% | 18.77% |
| Wind speed | 5,166 | 0 | 0 | 24 | 5,142 | Undefined | 0.00% | 0.00% |
| Wind direction with elevated speed | 4,962 | 0 | 0 | 23 | 4,939 | Undefined | 0.00% | 0.00% |
| Pooled | 20,436 | 221 | 855 | 738 | 18,622 | 20.54% | 23.04% | 4.39% |

Precision is TP/(TP+FP), recall is TP/(TP+FN), and false-alarm rate is FP/(FP+TN). The pooled count is across metric-hours sharing the same station and dates. The wind rules missed every positive event in this holdout. A zero false-alarm rate can accompany zero detected events. [Alert rules](phase4/config.py) · [Historical weather predictions](multimetric_results/lstm_test_predictions.csv)

**Live spot check.** The Hopsworks Forecast Ledger had 144 rows from 18 runs when queried. The audit required a 24-hour target horizon, issuance within the origin hour, a matured target and an exact station hour. It retained the latest applicable run per metric and target. Five matched hours from 10 to 16 December 2026 UTC yielded 20 metric-hours, all true negatives. Precision and recall are undefined. The observed false-alarm rate is 0/20. AQI, UV and rain alerts remain unscored here. The audit had no equivalent independent city-wide AQI or UV labels and did not establish a comparable rain observation protocol. The airport sample and historical results cannot establish live city-wide performance.

### 11.5 (C) Drift Detection Outcomes — Including an Important Negative Finding

**Data drift (72 checks, 9 features × 8 runs):** every check completed with `status: "evaluated"`, and **none** flagged drift. The per-feature statistics from the latest run tell a more interesting story than the headline:

| Feature | KS statistic | KS p-value | z-shift | Flagged? | Live mean | Reference mean |
|---|---:|---:|---:|:--:|---:|---:|
| `wind_speed_10m` | **0.9356** | `0` | 1.6028 | **No** | 3.7353 | 15.6950 |
| `pressure_msl` | **0.7292** | `0` | 1.2527 | **No** | 1017.4369 | 1009.2582 |
| `relative_humidity_2m` | **0.6613** | `0` | 1.5628 | **No** | 31.6311 | 65.5180 |
| `pm10` | **0.5444** | `0` | 0.7742 | **No** | 34.5718 | 65.1261 |
| `us_aqi` | **0.5442** | `0` | 0.2606 | **No** | 98.3689 | 90.4795 |
| `pm2_5` | **0.4352** | `0` | 0.1976 | **No** | 32.9136 | 29.2647 |
| `temperature_2m` | 0.2457 | `7e-06` | 0.2333 | No | 25.1842 | 26.3432 |
| `uv_index` | 0.1376 | `0.0381` | 0.2356 | No | 1.1544 | 1.7166 |
| `precipitation` | 0.0468 | `0.971` | 0.0823 | No | 0.0 | 0.0183 |

**This is a genuine finding that deserves to be stated plainly rather than buried.** Across all 72 data-drift checks, **48 exceeded the KS threshold of `0.35` with `p ≈ 0`**, yet **0 were flagged** — because the detection rule is **conjunctive**:

```python
drift_detected = (ks_stat >= 0.35 and ks_pval <= 0.01) and (z_shift >= 2.5)
```

and the z-shift **never exceeded `1.6028`** (maximum observed across all checks), against a threshold of `2.5`. The distributions have clearly changed shape — `wind_speed_10m` at `KS = 0.9356` is almost completely non-overlapping with its training distribution — but the *mean* has not moved 2.5 reference standard deviations, so the AND condition never fires.

Two causes are visible in the data. The `wind_speed_10m` case is **not meteorological drift at all**: it is the **km/h versus m/s unit inconsistency** of §9.8 showing up exactly where one would expect (live mean `3.74` versus reference mean `15.70` ≈ a factor of `4.2`). The `relative_humidity_2m` case (live `31.6%` versus reference `65.5%`) reflects a genuine dry late-November window against a three-year all-season reference. **In both cases the monitor correctly measured a large distributional difference and then declined to report it.** The conjunctive rule is conservative by design — it suppresses alarms from small windows — but on this evidence it is **too conservative to catch a unit-scale error**, which is precisely the class of fault a drift monitor should catch. §13 records making the rule disjunctive (or adding a standalone KS trigger) as a recommended improvement.

**Model drift (64 checks, 8 metrics × 8 runs):** all 64 recorded `status: "insufficient_observations"`, `score: null`, `action_taken: "pending_evaluation_awaiting_actual_observations"`, `matched_observations: 0` against `min_required_observations: 3`. This is correct and expected behaviour, not a failure: the forecasts target `T + 24h`, the actuals had not yet been ingested, and the agent's note records that *"future actuals are never fabricated."* **No model-drift measurement exists yet**, and none is claimed.

### 11.6 (C) LLM Call Success and Failure Behaviour — Reported Exactly

| Observation | Recorded value |
|---|---|
| Total logged LLM calls | **4** |
| `status: "SUCCESS"` | **0** |
| `status: "FAILED_FALLBACK_USED"` | **4 (100%)** |
| Error on all 4 | `GROQ_API_KEY not configured; deterministic fallback used.` |
| Model field | `llama-3.3-70b-versatile (fallback)` |
| Latency | `0.013`–`0.057 ms` (template execution, **not** network latency) |
| Entries in `agent_failure_log.jsonl` | **4** — every failure dual-logged as designed |
| Reports produced | **4 of 4** — a bulletin was generated on every invocation |

**Stated without ambiguity: no successful live LLM call is recorded anywhere in this repository.** All four Weather Report Agent invocations fell back to the deterministic template because `GROQ_API_KEY` was not configured in the local environment. Consequently:

- The **fallback path is well evidenced**: it ran 4/4 times, produced a coherent news-style bulletin each time (e.g. *"KARACHI 24-HOUR WEATHER & AIR QUALITY REPORT (Valid for 2026-11-26T23:00:00 Asia/Karachi)"*), logged prompt, response, latency, status and error, and dual-wrote to the failure log. **Graceful degradation is demonstrated.**
- The **live Groq LLM path is unverified in these logs**. The Groq client code exists, is covered by unit test 04 (success *and* fallback logging), and `GROQ_API_KEY` is wired into the hourly workflow — but **no recorded run has exercised it successfully**. No claim is made about LLM reliability, latency or output quality.
- The sub-millisecond latencies must **not** be read as LLM performance; they are deterministic template generation times.

### 11.7 (C) Fallback Behaviour — Demonstrated

Three distinct fallback mechanisms are evidenced in the implementation and logs:

1. **LLM → deterministic template** — 4/4 recorded invocations; a report was still produced every time, and the pipeline never failed.
2. **Feature source** — remote Hopsworks `weather_features` v2 or local `merged_data.csv`, with `feature_source` recorded. In remote mode, **model artifacts deliberately do not fall back locally** (test 08) so a registry failure cannot silently serve a stale model.
3. **Shared-state restoration** — `shared_state.json` → local ledger reconstruction → remote `forecast_ledger` v1 reconstruction (test 11), which is what makes stateless CI runners viable.

### 11.8 Evidence limits

The November local sample is retained in §§11.3–11.7. The later live observations below establish delivery of forecasts, alert output, the bulletin fallback and Hopsworks logs. Alert precision and recall, drift-detection effectiveness, sustained online accuracy and uptime remain unmeasured. [Final submission checklist](SUBMISSION_CHECKLIST.md)

### 11.9 Live operational verification, 15 December 2026 PKT

| Check | Result |
| --- | --- |
| Hourly ingest and forecast | The workflow succeeded. Hopsworks UV and engineered-feature materialization each recovered after one retry. All four LangGraph agents succeeded. The run read 88 prior forecast records from Hopsworks. [Hourly run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49364975225) |
| Bulletin and alerts | The deployed app showed a bulletin for 15 December at 23:00 PKT. Agent Activity displayed three AQI advisories and six logged fallback or failed calls. The latest bulletin used deterministic fallback. [Dashboard](https://agentweather.streamlit.app/) |
| Remote drift checks | The app displayed nine data-drift and eight model-drift checks for the same run. Seven outputs matched two actuals each, below the three required for a model-drift score. UV lacked verified ground actuals. No threshold breach occurred. GitHub therefore skipped the team issue and extra training jobs. [Hourly run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49364975225) |
| Training and promotion | The live gate made eight decisions and retained all incumbents or persistence baselines. The validation artifact was uploaded. [Training run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49364597148) |
| Local verification | All 18 agent tests passed. Separate fixture checks verified 24 hazard messages across eight forecast outputs and three audiences, continuous historical timestamps, no overlap across the purged split, and RMSE, MAE and R² coverage. |


### 11.10 Follow-up verification, 15 December 2026 PKT

| Check | Result |
| --- | --- |
| Shared historical and live pipeline | The provider-backed date-range run returned 96 aligned rows, 72 supervised rows and 24 forecast-only rows. The full archive replay produced 26,304 aligned hours. [Ingestion entry point](ingest_features.py) |
| Raw tables | A fresh Feature Query Service session read a sample from each of `raw_aqi` v2, `raw_weather` v2 and `raw_uv` v1. The hourly Actions logs verify the uploads. [Hourly run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49526227375) |
| Complete state persistence | The hourly smoke run saved `run_20261215T112102Z_033de479` in `forecast_ledger_state` v1. A fresh process restored eight forecasts, 213 live feature rows, drift events and agent statuses from Hopsworks. A second Actions runner restored that checkpoint and wrote `run_20261215T114224Z_e570240f`. [Checkpoint write run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49526227375) · [Clean-runner restore](https://github.com/anwarkhushk/AgentWeather/actions/runs/49530167687) |
| Duplicate alert handling | Regression tests verified that a continuing same-severity hazard remains active without another hourly bulletin. A changed severity or a recurrence after clearing triggers a new bulletin. The smoke run recorded zero active advisories and skipped the non-daily bulletin. [Hourly smoke run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49526227375) |
| Pre-training EDA and promotion | The live training run uploaded the EDA summary and ten plots before model fitting. AQI LSTM v3 qualified and the final registry artifacts passed hash verification. [Training run and artifacts](https://github.com/anwarkhushk/AgentWeather/actions/runs/49527643077) |
| Dashboard | Streamlit displayed run `run_20261215T112102Z_033de479`, a forecast target of 16 December 16:00 PKT, zero active alerts and Hopsworks Forecast Ledger as the model-drift history source. The same browser session then picked up a later forecast run without a reload or manual data refresh. Forecast Analytics identified the serving model as AQI LSTM v3 and showed 93.2 US AQI for that target. The most recent recorded bulletin retained its original date and source. [Public Streamlit dashboard](https://agentweather.streamlit.app/) |
| Latest drift result | The second hourly run used 112 remote forecast ledger rows. Six outputs matched two actuals each, AQI v3 matched zero, and model drift remained unscored. UV still lacks an independent ground observation. No threshold breach occurred, so the drift issue and extra training jobs were skipped. [Latest hourly run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49530167687) |
| GitHub scheduling | Both GitHub workflows are active. The hourly schedule runs at minute 23, with the daily bulletin at 07:23 PKT and daily training at 07:43 PKT. As of 15 December 16:51 PKT, GitHub had yet to record a native schedule event for the tested revision. Earlier scheduled results and post-fix manual results are listed above. [Actions history](https://github.com/anwarkhushk/AgentWeather/actions) |
| Regression suite | All 22 tests passed, including archive labels, full checkpoint restore, alert transitions and model artifact integrity. |

---

### 11.11 Final production verification, 17 December 2026 PKT

| Requirement | Evidence |
|---|---|
| Native hourly ingestion and persistence | The three scheduled hourly-workflow runs on the audited revision finished successfully. The latest run stored eight forecasts and a checkpoint with 245 input rows. Its origin matched the newest Hopsworks observation at 17 December 00:00 PKT, with target 18 December 00:00 PKT. [Scheduled hourly run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49880437319) |
| Scheduled daily bulletin and training | The daily-mode run generated a deterministic bulletin and Hopsworks retained it. Scheduled daily training finished with EDA and validation artifacts. [Scheduled bulletin and drift retraining](https://github.com/anwarkhushk/AgentWeather/actions/runs/49810656126) · [Scheduled daily training](https://github.com/anwarkhushk/AgentWeather/actions/runs/49811347299) |
| Live drift response and notification | Hopsworks recorded nine breach decisions across three runs. The latest breached temperature (2.6003), humidity (1.5501) and wind direction (2.3795) against a ratio threshold of 1.35. The notification assigned the only repository collaborator and retraining completed. Assignment is verified. Inbox delivery and acknowledgement were outside the available evidence. [Assigned drift issue #5](https://github.com/anwarkhushk/AgentWeather/issues/5) · [Drift retraining validation artifact](https://github.com/anwarkhushk/AgentWeather/actions/runs/49880437319/artifacts/17041181679) |
| AQI promotion and explanation | The drift run promoted v5 at validation RMSE 17.2596 versus v4 at 17.3828 and persistence at 25.7781. The latest forecast served v5. A read-only refresh verified registry SHA-256 hashes and reconstructed the exact contiguous 24-hour, eight-feature input. Integrated Gradients reproduced 87.4761 AQI within 0.000047 AQI. The public Streamlit Explainability view displayed the v5 snapshot and matching production run. A local rendering test also passed. [Scheduled hourly run](https://github.com/anwarkhushk/AgentWeather/actions/runs/49880437319) · [AQI v5 explanation](phase6/explainability/aqi_registry_explanation.json) · [Archived AQI v3 explanation](phase6/explainability/aqi_registry_explanation_v3.json) |
| Free hosting and Feature Store | Streamlit Community Cloud displayed the production forecast and is a free hosting service. The public repository uses standard GitHub-hosted runners. Hopsworks Feature Store and Registry access are verified, while the project account's subscription tier requires account evidence. [Live dashboard](https://agentweather.streamlit.app/) · [Streamlit hosting](https://docs.streamlit.io/deploy/streamlit-community-cloud) · [GitHub Actions billing](https://docs.github.com/en/actions/concepts/billing-and-usage) · [Hopsworks pricing](https://www.hopsworks.ai/pricing) |

The hourly workflow declares one run at minute 41, including the daily bulletin at 07:41 PKT. GitHub created two hourly-workflow records on 16 December PKT and the next at 00:07 on 17 December. Gaps between the three records were 5h 33m 17s and 5h 24m 55s. Their API `run_started_at` values equal `created_at`. The daily bulletin and training records appeared 11h 01m and 10h 53m after their declared slots. Execution logs show successful workflows, including one transient Hopsworks materialization failure resolved by the existing retry. The missing run records point to a gap before application execution. GitHub documents that it may delay or drop schedule events. Its API does not expose the cause of each absent event. [GitHub scheduler documentation](https://docs.github.com/en/actions/how-tos/troubleshoot-workflows#scheduled-workflows-running-at-unexpected-times) · [Actions history](https://github.com/anwarkhushk/AgentWeather/actions)

The existing manual recovery is to dispatch the hourly workflow on `main` after confirming no ingestion run is pending or active and Hopsworks is stale. The earlier manual run verified that path. An unattended recovery would require an independent trigger with scoped repository access and an idempotency check against the intended hour. There is no independently provisioned trigger available to verify in this audit. The native cadence remains a submission blocker. [Verified manual dispatch](https://github.com/anwarkhushk/AgentWeather/actions/runs/49530167687)

## 12. Challenges and Solutions

Each challenge below is supported by specific repository evidence — a code safeguard, a documented decision, or an artifact.

### 12.1 API Availability and Data Quality

**Challenge.** Three external APIs on different cadences, with the UV endpoint proving the least reliable in CI.

**Solution.** `fetch_uv.py` is wrapped in a **3-attempt retry with 15 s / 30 s backoff**, which validates the written CSV on each attempt and, on exhaustion, **aborts the workflow rather than fabricating UV data** (`"Aborting without fabricated UV data"`). `fetch_weather.py` and `merge_data.py` outputs are verified for existence, non-emptiness, row count and required columns. Stale generated CSVs are deleted before every fetch so a failed previous run cannot leak forward.

### 12.2 Mixed Data Cadences and Time Alignment

**Challenge.** AQI and UV arrive hourly; OpenWeather arrives every 3 hours. Naively concatenating them yields a frame that is two-thirds empty.

**Solution.** `merge_data.py` aligns weather onto the hourly AQI/UV index and interpolates to hourly, then inner-joins on the overlapping window. The 3-hour precipitation accumulation semantics are **preserved rather than reinterpreted** as hourly rainfall. Result: 103 complete hourly rows, 0 duplicate timestamps, 0 missing values in source features.

### 12.3 Missing Observations — Handled Three Different Ways

**Challenge.** Different variables fail differently, and a single imputation policy would corrupt at least one of them.

**Solution.** Type-aware, bounded handling (§3.3): linear interpolation limited to 2 consecutive rows for continuous weather; **circular sin/cos interpolation for wind direction** to avoid `0°/360°` errors; forward fill for categorical and accumulated fields; **no interpolation at all for AQI and UV**; and **engineered-feature `NaN`s left as `NaN` rather than zero-filled**, since an undefined rate of change is not the same statement as "no change".

### 12.4 The 44% Missing `precipitation_probability` Column

**Challenge.** The auxiliary archive does not record `precipitation_probability` before `2024-04-25 14:00`, leaving `11,602` nulls (`44.11%`) — `11,534` of them one contiguous leading block.

**Solution.** Neither impute 44% of a column nor discard 16 months of archive. Phase 3 **excluded raw `precipitation_probability` from the feature matrix** and defined a complete, fully-observed binary target instead: `target_rain_probability_24h = (precipitation.shift(-24) > 0.1)`. `uv_index` from the same file is complete and was retained. Documented in `EDA_REPORT.md` §2 with the exact null timeline.

### 12.5 Feature Store Schema Compatibility

**Challenge.** Hopsworks `raw_aqi` v2 types `us_aqi` as `bigint`. A float AQI value, a `NaN`, or an internal gap would either fail the insert or silently corrupt the Feature Group.

**Solution.** The hourly workflow contains a dedicated AQI validation step that: requires `us_aqi`/`pm2_5`/`pm10` to be present; trims **only trailing** incomplete rows while **raising on internal missing records** (`"Internal missing AQI records at rows ...; refusing upload"`); raises on non-finite values; **refuses to round fractional `us_aqi`** (`"Fractional us_aqi values found; refusing to round"`); casts to `int64`; and **re-reads the saved CSV** to confirm the integer dtype survived the round-trip. Separately, `feature_store_data.py` validates the canonical column list, duplicate and non-monotonic timestamps and the expected row counts (`26,112` / `20,865` / `24` / `5,223`) on every training load, so a schema regression fails the pipeline instead of retraining on wrong data.

### 12.6 Concurrent Feature Store Writes

**Challenge.** Hourly ingestion and daily training both write to Hopsworks; an insert during an active offline materialisation job risks inconsistency.

**Solution.** **Both** workflows poll `offline_fg_materialization` executions every 20 s for up to 600 s before proceeding, raising on timeout, and both use `concurrency` groups with `cancel-in-progress: false` so overlapping scheduled runs queue instead of cancelling.

### 12.7 Historical Data Alignment and Temporal Integrity

**Challenge.** A `-24` **row** shift equals a `-24` **hour** shift only if the index has no gaps, and a 24-hour-ahead target makes train/test leakage easy to introduce accidentally.

**Solution.** `target_engineering.py` reconstructs the expected hourly `date_range` and **raises `ValueError` if timestamps are not continuous** before shifting. `prepare_training_data.py` removes a **24-row purge band** before the split and **asserts** `train.max() + 24h < test.min()`. `prepare_all_targets.py` **reuses the exact Phase 2A split timestamps** so both tasks share one split. `train_multimetric_rf.py` and `train_multimetric_lstm.py` apply a **second 24-row purge** at the inner validation boundary. Verified outcome: boundary delta `25.0 h`, `0` overlapping timestamps, `20,865 + 24 + 5,223 = 26,112`.

### 12.8 Model Selection When the Baseline Wins

**Challenge.** Three targets — precipitation amount, UV and wind speed — were not beaten by any trained model. The tempting resolution is to ship an ML model anyway so the system looks sophisticated.

**Solution.** The promotion gate (`model_promotion.py::should_promote`) requires a candidate to beat **both** the incumbent **and** the Naive baseline, and it was **not relaxed**. Those three targets ship `RETAIN_BASELINE`, the comparison SARIMAX models remain registered but unused, and the Forecast Agent records `comparison_model_prediction` in every ledger entry so the rejected alternative stays visible. Phase 6 then explained the baselines **exactly** (100% lag-0 attribution, completeness error `0.0`) rather than leaving them as unexplained holes.

### 12.9 Zero-Inflated, Heavy-Tailed Rainfall

**Challenge.** Precipitation is `93.66%` exact zeros with skewness `+26.62` and `|r| ≤ 0.10` against every feature. Regression on rainfall amount is close to hopeless at this horizon.

**Solution.** **Split the problem.** Rainfall *amount* stayed a regression target (where the baseline won), while rain *occurrence* was reframed as **binary classification** with a `> 0.1 mm` threshold, a `class_weight="balanced_subsample"` Random Forest, **PR-AUC** as the headline metric (appropriate for a `2–5%` positive class, unlike ROC-AUC), and a **threshold swept on validation** (`0.05`→`0.95`). This is where ML genuinely paid off: PR-AUC `0.2083` versus Naive `0.1304`, a `~60%` relative gain.

### 12.10 Circular Wind Direction

**Challenge.** Degrees wrap at `0°/360°`, so linear interpolation, linear means, linear boxplots and linear regression are all invalid.

**Solution.** Circular handling at **every** stage: sin/cos interpolation in Phase 1; `wind_direction_sin`/`cos` as model targets in Phase 2; a two-head multi-target LSTM with `atan2(sin, cos) mod 360°` reconstruction and **vector** MAE/RMSE/R² as the selection metric in Phase 3; 2-D vector RMSE for model drift in Phase 4; circular mean, mean resultant length `R̄` and circular SD with polar wind roses in the EDA; and **circular angular sensitivity in degrees** in the explainability layer. Circular MAE in degrees is also reported throughout for interpretability (selected LSTM: `28.50°`).

### 12.11 Artifact and Registry Handling

**Challenge.** Model artifacts are `.gitignore`d (`*.pkl`, `*.keras`, `registry_artifacts/`), so a stateless CI runner has no local models — and silently falling back to a stale local copy would be worse than failing.

**Solution.** `_resolve_registry_artifact_dir()` downloads from the Hopsworks Model Registry in remote mode and **raises rather than falling back locally** (test 08); offline mode uses verified `registry_artifacts/`. Registration scripts attach a `metadata.json` (target, features, horizon, framework, validation metrics) to every model. `phase5_promote_models.py` adds a **freshness gate** via `.phase5_training_start_epoch`, rejecting stale artifacts as `REJECTED_STALE_OR_MISSING_ARTIFACTS`. Phase 6 verified that every local artifact matches its registry copy **byte-for-byte by MD5**.

### 12.12 Agent State Persistence on Stateless Runners

**Challenge.** LangGraph state must survive across hourly runs, but GitHub Actions runners start empty every time.

**Solution.** A three-step restoration chain in `ledger_store.load_previous_shared_state()`: `shared_state.json` → local `forecast_ledger.jsonl` reconstruction → remote Hopsworks `forecast_ledger` v1 reconstruction, with `reconstruct_shared_state_from_ledger_records()` normalising records and recording the `source`. Covered by test 11.

### 12.13 Cross-Family Explainability

**Challenge.** One explainability method cannot cover an LSTM, a linear state-space model, a tree ensemble and an analytical identity — and **`shap` and `lime` are not installed** in the project environment.

**Solution.** A per-model method, each exact or near-exact for its own structure (§9.1), with **numerical verification for every one** (§9.2) and **explicit method labelling** where a method is an approximation of a better-known one — Saabas tree-path attribution is labelled "**NOT exact TreeSHAP**" in the report, in the summary JSON and in the dashboard UI. **No SHAP or LIME result is claimed anywhere**, and no package was installed for Phase 6.

### 12.14 The Wind-Speed Unit Inconsistency

**Challenge.** Discovered during Phase 6: the historical archive is in **km/h** while the live feed is in **m/s**, and `feature_adapter.py` maps `wind_speed → wind_speed_10m` with **no `× 3.6` conversion**. Every ML model therefore receives live wind speeds about `3.6×` below their training scale.

**Solution (partial, and deliberately so).** Phase 6 was scoped to be read-only with respect to Phases 1–5, so **no Phase 4 file was modified**. Instead the issue was **documented in three places** — `EXPLAINABILITY_REPORT.md` §4.1, the dashboard README, and the dashboard UI labelling — and **quantified** in the local explanations (`−10.95` US AQI in the AQI LSTM; `+0.32 °C` in the temperature SARIMAX; `#2` vector attribution in the wind-direction LSTM; `z = −1.60 SD`). It also surfaced independently in the drift log (`wind_speed_10m` KS `0.9356`, live mean `3.74` vs reference `15.70`). **This remains an open defect**, carried into §13 as the highest-priority fix.

### 12.15 Dashboard Deployment Constraints

**Challenge.** The pipeline environment does not include Streamlit or Plotly, and Streamlit Community Cloud needs a requirements file beside the entrypoint — but modifying the root requirement files would disturb the CI environment.

**Solution.** A fully **isolated** `phase6/dashboard/requirements.txt` and a script-level `phase6/dashboard/.streamlit/config.toml`, leaving the repository root untouched. All data paths resolve relatively from `parents[2]`. The dashboard degrades gracefully when optional large CSVs are absent, supports credential-free local fallback, and documents a local virtual-environment workflow. Public deployment uses securely configured Hopsworks secrets for remote observations (§10.8).

---

## 13. Limitations and Future Improvements

The two halves of this section are kept strictly apart. **§13.1 describes what is true of the system today. §13.2 describes work that has *not* been done.** Nothing in §13.2 is implemented.

### 13.1 Current Limitations

**Data and units**

1. **Wind-speed unit inconsistency (highest-priority defect).** Historical `wind_speed_10m` is **km/h**; live `wind_speed` is **m/s**; `phase4/feature_adapter.py` maps between them with **no `× 3.6` conversion**. All five ML models receive live wind speeds `~3.6×` below their training scale (`z = −1.60 SD` at `3.77 m/s`), measurably distorting the AQI LSTM (`−10.95` US AQI), the temperature SARIMAX (`+0.32 °C`) and the wind-direction LSTM (`#2` vector attribution). **Unfixed.**
2. **Live ingestion collects forecasts, not observations.** The hourly path uses API forecast values; weather is interpolated from 3-hourly to hourly, so two of every three hourly weather rows are interpolated rather than measured.
3. **Mixed historical source types.** Weather and AQI come from reanalysis/observation archives; `uv_index` and `precipitation_probability` come from a historical-*forecast* archive.
4. **`precipitation_probability` is 44.11% missing** and consequently excluded from the feature matrix.
5. **The live inference window is 103 rows**, so `aqi_lag_168` relies on edge imputation.
6. **Precipitation standardisation is poor.** With `93.66%` zeros, a wet hour can appear at `z = +57.6 SD` in the SARIMAX inputs.
7. **Feature Group keying is inconsistent** — the live path uses `primary_key=["location"]`, the historical path `primary_key=["timestamp"]`.
8. **`.env.example` is out of date** — it lists an unused `AQICN_TOKEN` and omits `GROQ_API_KEY`.
9. **Root `requirements.txt` is not a project dependency manifest.** It is a full system `pip freeze` including unrelated OS packages (`apturl`, `cupshelpers`, `pygame`, `moviepy`, `ollama`, `ubuntu-drivers-common`) and does **not** pin `hopsworks`, `tensorflow`, `scikit-learn` or `statsmodels`. Only `requirements-ci.txt` is a correct, reproducible manifest.
10. **No root `README.md`.** The repository has no top-level entry-point document.

**Modelling and evaluation**

11. **Three of eight sub-targets use a Naive baseline**, not a trained model: precipitation amount, UV index, wind speed.
12. **A single chronological split**, not rolling-origin cross-validation. All validation conclusions rest on one period.
13. **Two champions are not confirmed by test results.** AQI: RF beat the selected LSTM on test (`13.6621` vs `14.3447` RMSE); wind direction: SARIMAX beat the selected LSTM (vector RMSE `0.3911` vs `0.4196`; circular MAE `24.74°` vs `28.50°`). Both validation margins were under `3%`. Selections were **not** revised, to protect the held-out set.
14. **Precipitation selection reverses on test.** The selected baseline degrades to RMSE `0.8152`, R² `−0.8749` on the monsoon-containing test window, while the ML models reach `~0.59`. The baseline is correct under the validation-only protocol but is **not** the better model on wet periods.
15. **Rain probability remains weak** — test F1 `0.2166`, PR-AUC `0.1506`, precision `0.1546` at threshold `0.15`.
16. **Wind speed is poorly forecast by everything** — best test R² `0.4183`, and every ML family had negative validation R².
17. **Point forecasts only.** One `T + 24h` value per metric; no prediction intervals, no ensembles, no multi-horizon curve.
18. **Threshold ambiguity in production.** The monsoon-validated rain threshold is `0.15` but the registered incumbent is `0.05`; both are recorded per forecast rather than one being authoritative.
19. **The SARIMAX models are linear exogenous regressions** (`order=(0,0,0)`), carrying no autoregressive or seasonal-differencing structure.
20. **Modest training budget** — LSTMs train for `epochs=15` with `patience=3`; no hyperparameter search was performed for any family.

**Agents, MLOps and monitoring**

21. **Drift effectiveness remains unmeasured.** The November sample included a wind-speed unit mismatch. The current live path compares wind in aligned units. The latest model-drift check had two matched actuals per applicable metric, below the three required for scoring.
22. **Groq remains unverified live.** The deterministic bulletin fallback is verified.
23. **Alert performance varies by hazard.** The independent historical station audit found low recall overall and no wind detections. The live spot check had no positive events. See §11.4.
24. **AQI LSTM v5 promotion and explanation are verified.** Cross-family promotion still requires compatible inference adapters.
25. **Live drift notification and retraining passed.** AQI v5 still awaited matched actuals in the latest audited run and UV lacks a ground reference.
26. **Hourly delivery failed the audited cadence.** Native workflows passed when created, with more than five hours between observed runs. The sample does not establish uptime.
27. **Remote state and repeated hazards.** The linked Forecast Ledger checkpoint persists each complete run. A sustained same-severity hazard remains visible as active while hourly news generation waits for a new alert.
28. **The public dashboard was verified.** It reads Hopsworks when available and shows fallback or unavailable data when needed. It is scoped to Karachi.

### 13.2 Recommended Future Improvements (Not Implemented)

> Everything below is **proposed work**. None of it is present in the current system.

**Priority 1 — correctness**

1. **Fix the wind-speed unit conversion.** Apply `× 3.6` in `feature_adapter.py` (or normalise at ingestion), then **re-validate every ML model's live predictions**, since all five currently consume mis-scaled wind speed.
2. **Make the data-drift rule disjunctive** — flag on `(KS ≥ 0.35 and p ≤ 0.01)` **or** `z ≥ 2.5`, and add a dedicated unit-scale sanity check comparing live and reference medians by ratio, so a `3.6×` scale error is caught automatically.
3. **Add an end-to-end unit/range contract test** asserting that every live feature falls within its training distribution's plausible range before inference.

**Priority 2 — evaluation rigour**

4. **Replace the single split with rolling-origin (expanding-window) cross-validation**, which would resolve the unconfirmed AQI and wind-direction champion choices rather than leaving them to one period's noise.
5. **Select on seasonally-stratified validation**, so a near-dry validation window cannot decide the precipitation champion.
6. **Reconsider the AQI and wind-direction champions** under the new protocol — RF and SARIMAX respectively were better on test.
7. **Run hyperparameter search** (LSTM width/depth/sequence length, RF depth and estimators, SARIMAX feature subsets) with a longer training budget.
8. **Add prediction intervals** via quantile regression, conformal prediction or deep ensembles, and report calibration.

**Priority 3 — capability**

9. **Extend to multi-horizon forecasts** (`+1 h` … `+72 h`) rather than a single `+24 h` point.
10. **Improve rain modelling** with monsoon-specific features (pressure tendency, humidity advection, dew-point depression), gradient-boosted alternatives, and explicit calibration — then settle on **one** authoritative decision threshold.
11. **Resolve the wind-speed problem properly** with richer predictors (pressure gradients, sea-surface temperature, land/sea-breeze indices) rather than retaining persistence.
12. **Extend to multiple cities** using the existing single-city pipeline as a template.

**Priority 4 — MLOps maturity**

13. **Extend gated promotion to more model families** as compatible inference adapters and validation evidence become available.
14. **Track remote logging availability** once a sustained schedule history is available.
15. **Operate long enough to actually measure what is currently unmeasured** — online forecast accuracy against realised actuals, model-drift ratios, alert precision and recall over a period containing real hazard events, and live LLM success rate and latency.
16. **Configure `GROQ_API_KEY`** and record genuine LLM call metrics.
17. **Add data-quality unit tests to CI** for schema, ranges, monotonicity and class balance.

**Priority 5 — delivery and housekeeping**

18. **Capture dated dashboard screenshots** alongside the live link.
19. **Replace root `requirements.txt`** with a real project manifest (or delete it in favour of `requirements-ci.txt`).
20. **Keep the setup and evidence links current** as workflow and model revisions change.
21. **Update `.env.example`** — remove `AQICN_TOKEN`, add `GROQ_API_KEY`.
22. **Harmonise Feature Group primary keys** across the live and historical paths.
23. **Add alert delivery channels** (email, SMS, push, web) — currently alerts are generated and logged but never delivered to an end user.

---

## 14. Conclusion

AgentWeather set out to build an end-to-end automated system that forecasts six weather and air-quality metrics for Karachi 24 hours ahead, reasons over those forecasts with agents, automates itself, and explains itself. The core forecasting, training and deployed dashboard paths passed live verification. The brief audit identifies the production paths that still need evidence. [Final submission checklist](SUBMISSION_CHECKLIST.md)

**Technical achievements.**

- A **three-year, 26,304-row hourly archive** with zero duplicates, zero timestamp gaps and verified monotonicity, expanded into supervised 24-hour-ahead targets with **fully reconciled row arithmetic** (`26,304 − 168 − 24 = 26,112 = 20,865 + 24 + 5,223`) and a **verified 24-hour purge gap with zero train/test overlap**.
- **Six Hopsworks Feature Groups** across live and historical paths, with training served directly from the Feature Store behind schema, duplicate, monotonicity and row-count validation.
- **Four model families compared per target** under one chronological protocol, with champion selection on validation only and a promotion gate that requires beating both the incumbent and the Naive baseline. ML delivered a **~31% RMSE reduction on AQI** and a **~60% PR-AUC gain on rain probability**; three sub-targets correctly retained persistence.
- **Ten models registered** in the Hopsworks Model Registry with metadata, including deliberately non-selected comparison models, and **no existing version overwritten or deleted**.
- A **four-agent LangGraph system** with typed shared state, a conditional execution edge, a three-step state-restoration chain for stateless runners, graceful LLM fallback, and **five persistent audit logs** — 64 ledger entries, 136 drift checks, 4 dual-logged LLM calls — covered by **13 unit and integration tests**.
- **Two GitHub Actions workflows** with fail-fast secret validation, materialisation-job polling, stale-artifact removal, per-step output verification, bounded retry with backoff, strict dtype validation, concurrency control, and a drift-triggered `workflow_call` path.
- A **ten-plot EDA** that produced findings which directly explain the modelling results — the bimodal winter versus concentrated monsoon wind regime, `93.66%` precipitation zero-inflation with `|r| ≤ 0.10` to everything, and the `1.86%` → `4.98%` rain class shift between train and test.
- A **numerically verified explainability suite**: machine-precision exact linear decomposition for both SARIMAX models (`≤ 1.42e-14`), machine-precision Saabas attribution (`4.44e-16`), Integrated Gradients within `<0.3%` completeness error, exact identity attribution for all three baselines, and **byte-for-byte MD5 artifact verification** for the Phase 3 artifacts used in the original comparison.
- A **six-section read-only dashboard** with tiered caching, graceful degradation and explicit zero-versus-unavailable formatting.

Section 11.11 records the latest production verification, including native runs, successful drift response and the explanation for AQI v5. The independent alert audit appears in §11.4. Sustained hourly delivery and confirmation of the Hopsworks Free account tier remain open.

The strongest outcomes are **temperature** (test R² `0.937`, MAE `0.70 °C`), **UV** (R² `0.936`), **humidity** (R² `0.779`) and **AQI** (R² `0.554` with a `~30%` improvement over persistence). The weakest are **wind speed**, **precipitation amount** and **rain probability**, each with a documented physical reason and a concrete remediation path in §13.2. What exists today is an implemented, auditable forecasting system with scheduled automation and documented operational limitations — which is the right foundation for the improvements that follow.

---

## 15. Repository and Deployment Information

### 15.1 Repository

| Item | Value |
|---|---|
| **GitHub repository URL** | [AgentWeather GitHub repository](https://github.com/anwarkhushk/AgentWeather) |
| Default branch | `main` |
| Language / runtime | Python 3.10 |
| Reproducible dependency manifest | `requirements-ci.txt` (**use this one** — root `requirements.txt` is a system `pip freeze`, see §13.1) |
| Dashboard dependencies | `phase6/dashboard/requirements.txt` (isolated) |

### 15.2 Public Dashboard URL

| Item | Value |
|---|---|
| **Public dashboard URL** | [AgentWeather dashboard](https://agentweather.streamlit.app/) |

The public forecast and its Hopsworks run were checked on 17 December 2026 PKT. See §11.11 for the observed forecast and AQI explanation evidence.

### 15.3 Repository Layout

```
AgentWeather/
├── .github/workflows/
│   ├── hourly_ingestion.yml          # hourly at minute 23 — ingest + Phase 4 agents
│   └── daily_training.yml            # cron "43 2 * * *" + workflow_call — train/evaluate/review
├── DATA_HANDDLING.md                 # Phase 1 data-handling documentation
├── PHASE4_DOCUMENTATION.md           # Phase 4 agentic layer documentation
├── fetch_weather.py / fetch_aqi.py / fetch_uv.py / merge_data.py        # Phase 1 live path
├── fetch_historical_data.py / fetch_historical_auxiliary.py             # Phase 2 backfill
├── merge_historical_data.py / target_engineering.py
├── historical_feature_engineering.py / prepare_training_data.py / prepare_all_targets.py
├── feature_store_data.py             # Hopsworks Feature Store loaders + validation
├── upload_to_hopworks.py / upload_historical_feature.py / upload_multimetric_feature.py
├── baseline_model.py / random_forest_model.py / sarimax_model.py / lstm_model.py   # Phase 3 AQI
├── train_multimetric_rf.py / train_weather_sarimax.py / train_multimetric_lstm.py  # Phase 3 multi
├── evaluate_rain_classifier_candidate.py
├── compare_validations.py / final_test_evaluation.py
├── model_promotion.py / select_best_models.py / promotion_review.py
├── phase5_promote_models.py          # Phase 5 promotion gate (decision-only by default)
├── register_models.py / register_weather_models.py / register_remaining_models.py
├── run_phase4_agents.py              # Phase 4 CLI runner
├── phase4/                           # LangGraph agents (authoritative implementation)
│   ├── graph.py / state.py / config.py / feature_adapter.py / llm_client.py / ledger_store.py
│   └── forecast_agent.py / alert_agent.py / weather_report_agent.py / drift_agent.py
├── agents/                           # thin compatibility shim re-exporting phase4/
├── tests/test_phase4_agents.py       # 13 unit & integration tests
├── phase4_storage/                   # forecast ledger, shared state, call/failure/drift logs
├── multimetric_models/ · registry_artifacts/      # model artifacts (git-ignored)
├── multimetric_results/              # validation/test metrics, selection & promotion JSON
└── phase6/
    ├── AGENTWEATHER_FINAL_PROJECT_REPORT.md       # this report
    ├── eda/            run_eda.py · EDA_REPORT.md · eda_summary.json · plots/ (10 PNG)
    ├── explainability/ run_explainability.py · EXPLAINABILITY_REPORT.md
    │                   explainability_summary.json · plots/ (9 PNG) · tables/ (10 CSV)
    └── dashboard/      app.py · sections.py · charts.py · data_loader.py · styles.py
                        README.md · requirements.txt · .streamlit/config.toml
```

### 15.4 Local Dashboard Execution

```bash
# From the repository root
python3 -m venv .venv-dashboard
source .venv-dashboard/bin/activate          # Windows: .venv-dashboard\Scripts\activate
pip install -r phase6/dashboard/requirements.txt
streamlit run phase6/dashboard/app.py
```

The dashboard opens at `http://localhost:8501`. Configure Hopsworks credentials securely for remote observations; without them the dashboard can use the local CSV fallback.

### 15.5 Local Pipeline Execution

```bash
# Environment
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-ci.txt
cp .env.example .env     # then set HOPSWORKS_API_KEY, OPENWEATHER_API_KEY
                         # (and GROQ_API_KEY, which .env.example currently omits)

# Phase 1 — live ingestion
python fetch_weather.py && python fetch_aqi.py && python fetch_uv.py
python merge_data.py && python upload_to_hopworks.py

# Phase 2 — historical backfill (one-off)
python fetch_historical_data.py && python fetch_historical_auxiliary.py
python merge_historical_data.py && python target_engineering.py
python historical_feature_engineering.py && python prepare_training_data.py
python prepare_all_targets.py
python upload_historical_feature.py && python upload_multimetric_feature.py

# Phase 3 — training, evaluation and selection
python baseline_model.py && python random_forest_model.py
python sarimax_model.py && python lstm_model.py
python compare_validations.py && python final_test_evaluation.py
python train_multimetric_rf.py && python train_weather_sarimax.py
python train_multimetric_lstm.py && python evaluate_rain_classifier_candidate.py
python select_best_models.py && python promotion_review.py

# Phase 4 — agents (offline/safe mode)
python run_phase4_agents.py --run-type daily      # forecasts + alerts + drift + LLM bulletin
python run_phase4_agents.py --run-type hourly     # bulletin only if new alerts fire
python -m unittest discover -s tests -v           # 13 tests

# Phase 6 — EDA and explainability (read-only)
python phase6/eda/run_eda.py
python phase6/explainability/run_explainability.py
```

### 15.6 Deployment Platform

| Target | Platform | Status |
|---|---|---|
| Dashboard | **Streamlit Community Cloud** (free tier) — main file path `phase6/dashboard/app.py`, Hopsworks app secrets for remote observations | **Deployed; latest revision not independently verified** (§10.8) |
| Automation | **GitHub Actions**, `ubuntu-latest` | Workflows committed; no run logs committed, so no success-rate evidence exists |
| Feature Store & Model Registry | **Hopsworks** (serverless project) | In use |
| LLM | **Groq** Chat Completions (`llama-3.3-70b-versatile`) | Wired; `GROQ_API_KEY` unset in all recorded runs — 0 successful calls |

### 15.7 Operational Requirements

- **Python 3.10** (the version pinned in both workflows).
- **A Hopsworks account and project**, with `HOPSWORKS_API_KEY` set as a GitHub Actions secret. **Mandatory** — both workflows fail fast without it.
- **An OpenWeather API key** (`OPENWEATHER_API_KEY`) as a GitHub Actions secret. **Mandatory** for the hourly workflow. The Open-Meteo endpoints require no key.
- **A Groq API key** (`GROQ_API_KEY`) — **optional**; absence produces a logged deterministic fallback rather than a failure.
- **Six Hopsworks Feature Groups** must exist: `raw_aqi` v2, `raw_weather` v2, `raw_uv` v1, `weather_features` v2, `historical_aqi_features` v1, `historical_multimetric_features` v1.
- **Ten registered models** must exist in the Model Registry (§5.11); in remote mode the Forecast Agent **raises rather than falling back** to local artifacts.
- **Three optional Feature Groups** for remote log writes (`forecast_ledger` v1, `agent_call_log` v1, `drift_log` v1), used only when `AGENTWEATHER_ENABLE_REMOTE_WRITES=true`.
- **Workflow budget:** hourly job timeout 45 min, daily training job timeout 90 min; both poll Hopsworks materialisation jobs for up to 600 s before proceeding.
- **Minimum data requirement for inference:** `merged_data.csv` must contain **≥ 24 valid hourly rows** (the LSTM sequence length), enforced as a workflow gate.
- **Model artifacts are `.gitignore`d** (`*.pkl`, `*.keras`, `registry_artifacts/`), so CI depends on the Hopsworks Model Registry being populated and reachable.

---

## Appendix A — Report Section Outline

| § | Section |
|---|---|
| — | Cover page: title, program, project description, technologies, repository & dashboard URLs |
| — | Executive Summary |
| 1 | Introduction and Project Objectives — problem statement, motivation, 10 objectives, scope, six metrics / eight sub-targets |
| 2 | System Architecture — end-to-end description, Mermaid architecture diagram, implementation-grounded notes |
| 3 | Phase 1 — Feature Pipeline Development |
| 4 | Phase 2 — Historical Data Backfill and Target Generation |
| 5 | Phase 3 — Model Training and Evaluation — families, methodology, purge strategy, baselines, metrics, full validation tables, **final selection table**, Naive rationale, **rain-probability nuance**, held-out test results, registry integration |
| 6 | Phase 4 — LangGraph Multi-Agent System — graph & shared state, four agents, Mermaid execution diagram, logs, remote/local behaviour, tests, limitations |
| 7 | Phase 5 — Automation and MLOps — workflows, drift-triggered training, promotion decisions, secrets, reliability mechanisms |
| 8 | Phase 6 — Exploratory Data Analysis — inventory, missingness, distributions/outliers, temporal & diurnal, circular wind, correlations, split integrity |
| 9 | Phase 6 — Model Explainability — per-model methods, numerical verification, findings per model, **documented limitations**, RMSE reconciliation note |
| 10 | Phase 6 — Monitoring and Analytics Dashboard — stack, architecture, six sections, data integration, caching, UI, local execution, public deployment, screenshots note |
| 11 | Model and Agent Performance Evaluation — **(A) validation / (B) test / (C) operational / (D) unmeasured**, kept strictly separate |
| 12 | Challenges and Solutions — 15 evidence-backed challenges |
| 13 | Limitations and Future Improvements — **§13.1 current limitations (34) vs §13.2 proposed work (23), strictly separated** |
| 14 | Conclusion |
| 15 | Repository and Deployment Information — URLs, layout, execution instructions, platform, operational requirements |
| A–E | Appendices: outline, sources inspected, key results, unverifiable items, modification statement |

## Appendix B — Repository Sources and Artifacts Inspected

**Documentation (7 files):** `DATA_HANDDLING.md`, `PHASE4_DOCUMENTATION.md`, `phase6/eda/EDA_REPORT.md`, `phase6/eda/README.md`, `phase6/explainability/EXPLAINABILITY_REPORT.md`, `phase6/explainability/README.md`, `phase6/dashboard/README.md`. *(No root `README.md` exists.)*

**Phase 1–2 source:** `fetch_weather.py`, `fetch_aqi.py`, `fetch_uv.py`, `merge_data.py`, `upload_to_hopworks.py`, `fetch_historical_data.py`, `fetch_historical_auxiliary.py`, `merge_historical_data.py`, `target_engineering.py`, `historical_feature_engineering.py`, `prepare_training_data.py`, `prepare_all_targets.py`, `upload_historical_feature.py`, `upload_multimetric_feature.py`, `feature_store_data.py`.

**Phase 3 source:** `baseline_model.py`, `random_forest_model.py`, `sarimax_model.py`, `lstm_model.py`, `train_multimetric_rf.py`, `train_weather_sarimax.py`, `train_multimetric_lstm.py`, `evaluate_rain_classifier_candidate.py`, `compare_validations.py`, `final_test_evaluation.py`, `select_best_models.py`, `model_promotion.py`, `promotion_review.py`, `register_models.py`, `register_weather_models.py`, `register_remaining_models.py`.

**Phase 4 source:** `phase4/graph.py`, `state.py`, `config.py`, `feature_adapter.py`, `forecast_agent.py`, `alert_agent.py`, `weather_report_agent.py`, `drift_agent.py`, `llm_client.py`, `ledger_store.py`, `__init__.py`; `run_phase4_agents.py`; `agents/*` (shim); `tests/test_phase4_agents.py`.

**Phase 5 source & workflows:** `phase5_promote_models.py`, `.github/workflows/hourly_ingestion.yml`, `.github/workflows/daily_training.yml`, `requirements.txt`, `requirements-ci.txt`, `.env.example`, `.gitignore`.

**Model evaluation & selection artifacts (`multimetric_results/`, 23 files):** `final_model_selection.json`, `promotion_review.json`, `phase3_status.json`, `rain_validation_metrics.json`, `rain_classifier_monsoon_candidate.json`, `wind_direction_comparison.json`, `final_validation_comparison.csv`, `final_aligned_test_comparison.csv`, `aligned_model_comparison.csv`, `lstm_validation_metrics.csv`, `lstm_test_metrics.csv`, `rf_metrics_comparison.csv`, `sarimax_weather_metrics.csv`, `feature_columns.json`, `lstm_feature_columns.json`, and 8 per-target importance CSVs. **Root-level:** `validation_model_comparison.csv`, `final_test_comparison.csv`, `feature_importance.csv`.

**Model registry metadata:** `registry_artifacts/{aqi_lstm, aqi_random_forest, aqi_sarimax, temperature_sarimax, humidity_sarimax, precipitation_sarimax, uv_sarimax, wind_speed_sarimax, rain_probability_rf, weather_multimetric_lstm}/metadata.json`.

**Phase 4 operational logs (`phase4_storage/`):** `forecast_ledger.jsonl` (64 lines), `drift_log.jsonl` (136), `agent_call_log.jsonl` (4), `agent_failure_log.jsonl` (4), `shared_state.json`.

**Phase 6 artifacts:** `eda/eda_summary.json`, `eda/plots/` (10 PNG, all verified present), `explainability/explainability_summary.json`, `explainability/plots/` (9 PNG, all verified present), `explainability/tables/` (10 CSV), `dashboard/{app,sections,charts,data_loader,styles}.py`, `dashboard/requirements.txt`, `dashboard/.streamlit/config.toml`.

**Datasets (row/column counts independently verified):** `historical_aqi.csv`, `historical_weather.csv`, `historical_auxiliary_data.csv` (26,304 each), `historical_merged_data.csv` (26,304 × 10), `historical_featured_data.csv` (26,112 × 30), `training_data.csv` (20,865 × 30), `testing_data.csv` (5,223 × 30), `multi_metric_training_data.csv` (20,865 × 21), `multi_metric_testing_data.csv` (5,223 × 21), `merged_data.csv` (103 × 22), plus prediction CSVs.

## Appendix C — Important Results Included in This Report

1. **Final model selection for all 8 sub-targets** with validation scores, registry versions, selection statuses and rationale (§5.7).
2. **Complete validation comparison** of all four families on every target (§5.6).
3. **Complete held-out test comparison**, reported separately and never used for selection (§5.10).
4. **Rain-probability selection nuance** — RF wins on PR-AUC (`0.2083` vs `0.1304`) and probability RMSE (`0.2148` vs `0.2718`); Naive wins thresholded F1 (`0.3057` vs `0.3002`); candidate and incumbent are the same model (identical MD5); `promotion_candidate: false` means no new version registered (§5.9).
5. **Naive persistence rationale per target**, with physical explanations and the negative-R² caveat (§5.8).
6. **Two champions beaten on test** — AQI (RF `13.6621` vs LSTM `14.3447`) and wind direction (SARIMAX `0.3911` vs LSTM `0.4196`) — with the reason selections were not revised (§5.10).
7. **Precipitation selection reversal** on the monsoon test window (§5.10).
8. **Verified train/test integrity** — `20,865 + 24 + 5,223 = 26,112`, 25.0-hour boundary, 0 overlap (§4.6, §8.8).
9. **Full EDA statistics** — distributions, dual outlier methods, seasonality, diurnal cycles, circular wind statistics, training-only correlations (§8).
10. **Circular wind-direction regimes** — monsoon `R̄ = 0.85` concentrated W/SW (88.0%) vs winter bimodal `R̄ = 0.36` (§8.6).
11. **Explainability findings per model** with numerical verification to machine precision (§9.2–§9.7).
12. **Wind-speed unit inconsistency** — quantified effect on every affected model (§9.8, §12.14, §13.1).
13. **Drift-rule negative finding** — 48/72 checks exceeded `KS ≥ 0.35` at `p ≈ 0` yet 0 flagged, because max z-shift was `1.6028 < 2.5` (§11.5).
14. **LLM outcome stated exactly** — 4 calls, 0 successes, 4 `FAILED_FALLBACK_USED` (§11.6).
15. **Operational counts** — 8 runs, 64 ledger entries, 136 drift checks, 0 alerts, all sharing one `feature_timestamp` (§11.3).
16. **Naive test-RMSE reconciliation** between Phase 3 and Phase 6 row alignment, verified directly (§9.9).

## Appendix D — Submission sign-off

See the [final submission checklist](SUBMISSION_CHECKLIST.md) for the brief-by-brief review and each open verification item. Public dashboard and Actions evidence is linked in Repository and Deployment and §11.11. The retained November offline figures are historical evidence.

## Appendix E — Modification Statement

This submission audit updated this Markdown report and added the checklist. It inspected repository artifacts, ran local tests and data checks, and reviewed the public deployment and GitHub Actions evidence.
