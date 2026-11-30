# AgentWeather — Phase 4: Agentic Reasoning Layer Documentation

## 1. Architecture Overview

Phase 4 implements the **Agentic Reasoning Layer** using **LangGraph** (`StateGraph`) on top of the Phase 1–3 forecasting pipeline without modifying any Phase 1–3 ingestion, feature engineering, training, evaluation, or model registration files.

```
                      +-----------------------------+
                      |   Forecast Ledger State     |
                      | (Restored at start of run)  |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |       Forecast Agent        |
                      | - In-memory feature adapter |
                      | - 24h-ahead model inference |
                      | - Saves to Forecast Ledger  |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |         Alert Agent         |
                      | - Fixed configurable rules  |
                      | - 3 target audiences        |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |         Drift Agent         |
                      | - Two-sample KS + z-score   |
                      | - Model RMSE vs validation  |
                      | - Safe retrain trigger      |
                      +--------------+--------------+
                                     |
                  +------------------+------------------+
                  | (run_type == "daily"                | (hourly & no new
                  |  OR new_alerts_triggered)           |  alerts triggered)
                  v                                     v
   +-----------------------------+                    +-----+
   |    Weather Report Agent     |                    | END |
   | - Groq LLM + fallback       |                    +-----+
   | - Logs every LLM call       |                       ^
   +--------------+--------------+                       |
                  |                                      |
                  +--------------------------------------+
```

### Package Structure
- [phase4/__init__.py](file:///home/anwar/AgentWeather/phase4/__init__.py): Package initializer.
- [phase4/config.py](file:///home/anwar/AgentWeather/phase4/config.py): Central configuration for model artifact paths, Feature Group names/versions, hazard alert thresholds, drift parameters, and Groq LLM environment variables.
- [phase4/state.py](file:///home/anwar/AgentWeather/phase4/state.py): Typed shared graph state (`AgentWeatherState`) and record schemas (`ForecastEntry`, `AlertEntry`, `AgentCallLogEntry`, `DriftLogEntry`).
- [phase4/feature_adapter.py](file:///home/anwar/AgentWeather/phase4/feature_adapter.py): Pure in-memory transformation adapting Phase 1 live observations (`weather_features` v2 / `merged_data.csv`) to the exact feature schemas required by all Phase 3 models.
- [phase4/forecast_agent.py](file:///home/anwar/AgentWeather/phase4/forecast_agent.py): Forecast Agent implementation.
- [phase4/alert_agent.py](file:///home/anwar/AgentWeather/phase4/alert_agent.py): Alert Agent implementation.
- [phase4/weather_report_agent.py](file:///home/anwar/AgentWeather/phase4/weather_report_agent.py): Weather Report Agent implementation.
- [phase4/drift_agent.py](file:///home/anwar/AgentWeather/phase4/drift_agent.py): Drift Agent implementation.
- [phase4/llm_client.py](file:///home/anwar/AgentWeather/phase4/llm_client.py): Groq LLM client with latency tracking, failure logging, and deterministic fallback.
- [phase4/ledger_store.py](file:///home/anwar/AgentWeather/phase4/ledger_store.py): Persistent storage for the **Forecast Ledger**, **Agent Call Log** (including failure log), and **Drift Log**.
- [phase4/graph.py](file:///home/anwar/AgentWeather/phase4/graph.py): LangGraph `StateGraph` compilation and runner.
- [run_phase4_agents.py](file:///home/anwar/AgentWeather/run_phase4_agents.py): CLI runner for hourly and daily executions.
- [tests/test_phase4_agents.py](file:///home/anwar/AgentWeather/tests/test_phase4_agents.py): Automated unit and integration test suite.

---

## 2. Agent Responsibilities

### A. Forecast Agent ([phase4/forecast_agent.py](file:///home/anwar/AgentWeather/phase4/forecast_agent.py))
- Retrieves the latest live feature window from Hopsworks Feature Store (`weather_features` v2 when `--use-remote-hopsworks` is enabled) or from the local offline backup (`merged_data.csv`), explicitly recording `feature_source`.
- Transforms live observations in memory via [phase4/feature_adapter.py](file:///home/anwar/AgentWeather/phase4/feature_adapter.py) to match the exact training schemas (`8` features for `aqi_lstm`, `12` features for SARIMAX weather models, `19` features for `weather_multimetric_lstm` and `rain_probability_rf`).
- Produces a single **24-hour-ahead point forecast** (`target_timestamp = feature_timestamp + 24 hours`) for each of the eight required metrics, writes them to the **Forecast Ledger**, and populates the shared state.

### B. Alert Agent ([phase4/alert_agent.py](file:///home/anwar/AgentWeather/phase4/alert_agent.py))
- Checks all eight 24h-ahead forecasts against configurable hazard threshold rules in [phase4/config.py](file:///home/anwar/AgentWeather/phase4/config.py).
- Whenever a hazard triggers, emits three audience-specific alerts:
  1. `general_public`
  2. `sensitive_groups`
  3. `outdoor_workers`
- Each alert includes `metric`, `predicted_value`, `unit`, `severity`, `reason`, `audience`, `recommended_action`, `forecast_timestamp`, and `threshold_source`.

### C. Weather Report Agent ([phase4/weather_report_agent.py](file:///home/anwar/AgentWeather/phase4/weather_report_agent.py))
- Generates one news-style 24-hour weather and air-quality report synthesizing all eight forecasts and any triggered audience alerts.
- Uses the Groq Chat Completions API (`GROQ_API_KEY`) when configured, with a deterministic news-style bulletin fallback if `GROQ_API_KEY` is unset or an API error occurs.
- Logs every LLM call (`prompt`, `response`, `latency_ms`, `status`, `error`) to the **Agent Call Log** (failed calls are also written to `agent_failure_log.jsonl`).

### D. Drift Agent ([phase4/drift_agent.py](file:///home/anwar/AgentWeather/phase4/drift_agent.py))
- **Data Drift**: Compares live feature distributions against Phase 3 training distributions using the Two-Sample Kolmogorov-Smirnov (`scipy.stats.ks_2samp`) statistic and standardized mean shift ($z$-score).
- **Model Drift**: Automatically uses the live observation window (`live_features_df`) when no separate observation DataFrame is injected, matching historical Forecast Ledger entries by `target_timestamp` against verified actual observations across all eight metrics (including 2D sine/cosine vector RMSE for `Wind direction` and `(precipitation > 0.1)` Brier probability RMSE for `Rain probability`). When actual future observations are not yet available, reports `status="insufficient_observations"` and never fabricates future observations.
- Logs every drift event to the **Drift Log**, emits team notifications when drift crosses the configured threshold, and requests an extra training run safely without automatically overwriting or re-registering models.

---

## 3. Graph Workflow & Execution Schedule

In [phase4/graph.py](file:///home/anwar/AgentWeather/phase4/graph.py):
1. Prior shared state is loaded from the Forecast Ledger (`phase4_storage/shared_state.json`, falling back to local `phase4_storage/forecast_ledger.jsonl` or remote Hopsworks `forecast_ledger` v1 reconstruction on stateless runners).
2. `forecast_agent` executes first.
3. `alert_agent` executes next using the new 24h-ahead forecasts.
4. `drift_agent` executes next, evaluating data drift and model drift.
5. Conditional edge `should_run_weather_report` routes to `weather_report_agent` when `run_type == "daily"` **or** `new_alerts_triggered == True`; on `"hourly"` runs with no new alerts, `weather_report_agent` is skipped (`SKIPPED_HOURLY_NO_NEW_ALERT`).
6. Updated shared state is persisted back to the Forecast Ledger.

---

## 4. Model Selection & Inference Mapping

Phase 4 preserves all Phase 3 validation-based selection decisions from [final_model_selection.json](file:///home/anwar/AgentWeather/multimetric_results/final_model_selection.json) and [promotion_review.json](file:///home/anwar/AgentWeather/multimetric_results/promotion_review.json):

| Metric | Selected Model | Registry Artifact / Version | `promotion_candidate` | Selection Status | Inference Behavior |
|---|---|---|---:|---|---|
| **AQI** | LSTM | `aqi_lstm` v1 | `True` | `EXISTING_CHAMPION` | 24-hour sequence (`24 × 8`), scaled via `lstm_feature_scaler.pkl` & inverse-transformed via `lstm_target_scaler.pkl` |
| **Temperature (°C)** | SARIMAX | `temperature_sarimax` v2 | `True` | `EXISTING_CHAMPION` | Exogenous step forecast (`12` features) scaled via bundled `x_scaler` / `y_scaler` |
| **Humidity (%)** | SARIMAX | `humidity_sarimax` v1 | `True` | `EXISTING_CHAMPION` | Exogenous step forecast (`12` features) clamped to $[0, 100]\%$ |
| **Precipitation (mm)** | Naive Baseline | 24h Persistence (`precipitation_sarimax` v1 comparison) | `False` | `RETAIN_BASELINE` | Uses current observation at $T$ as 24h-ahead baseline for $T + 24\text{h}$; records SARIMAX comparison in metadata |
| **Rain probability** | Random Forest | `rain_probability_rf` v1 | `False` | `EXISTING_CHAMPION` | `predict_proba(X)[0, 1]` on `19` features; records monsoon-validated threshold `0.15` and registered threshold `0.05` |
| **UV Index** | Naive Baseline | 24h Persistence (`uv_sarimax` v1 comparison) | `False` | `RETAIN_BASELINE` | Uses current observation at $T$ as 24h-ahead baseline for $T + 24\text{h}$ |
| **Wind speed (m/s)** | Naive Baseline | 24h Persistence (`wind_speed_sarimax` v1 comparison) | `False` | `RETAIN_BASELINE` | Uses current observation at $T$ as 24h-ahead baseline for $T + 24\text{h}$ |
| **Wind direction (°)** | Multi-target LSTM | `weather_multimetric_lstm` v1 | `True` | `EXISTING_CHAMPION` | Predicts 24h-ahead `sin` & `cos` from `24 × 19` sequence and reconstructs circular degrees via $\operatorname{atan2}(\sin, \cos) \bmod 360^\circ$ |

---

## 5. Configurable Alert Thresholds & Sources

Configured in `DEFAULT_ALERT_THRESHOLDS` in [phase4/config.py](file:///home/anwar/AgentWeather/phase4/config.py) (note: the official project brief does not prescribe specific numerical cutoffs; thresholds are sourced from domain standards and remain configurable):

- **AQI (US EPA 40 CFR Part 58 Appendix G):** `>= 101` (`unhealthy_for_sensitive_groups`), `>= 151` (`unhealthy`), `>= 201` (`very_unhealthy`), `>= 301` (`hazardous`).
- **Temperature (PMD / WMO Karachi Heat Advisories):** `>= 35.0 °C` (`high_heat`), `>= 40.0 °C` (`extreme_heat`), `<= 10.0 °C` (`low_temperature`).
- **Precipitation (WMO / NDMA Rainfall Intensity):** `>= 2.5 mm` (`moderate_rain`), `>= 10.0 mm` (`heavy_rain`).
- **Rain probability (Phase 3 Validated Threshold & High-Confidence Advisory):** `>= 0.15` (`rain_watch`), `>= 0.60` (`high_rain_likelihood`).
- **Humidity (NOAA / OSHA Thermal Comfort):** `>= 85.0%` (`very_high_humidity`), `<= 20.0%` (`very_low_humidity`).
- **UV Index (WHO / WMO Global Solar UV Index Guide):** `>= 6.0` (`high_uv`), `>= 8.0` (`very_high_uv`), `>= 11.0` (`extreme_uv`).
- **Wind speed (WMO Beaufort Scale):** `>= 10.8 m/s` (`strong_wind`), `>= 17.2 m/s` (`gale_wind`).
- **Wind direction (Karachi Regional Synoptic Dust Transport Sector):** `0°–75°` (N/NE continental flow) coupled with wind speed `>= 8.0 m/s` (`continental_dust_corridor`).

---

## 6. Drift Methodology

- **Data Drift:** For each monitored feature (`us_aqi`, `pm2_5`, `pm10`, `temperature_2m`, `relative_humidity_2m`, `pressure_msl`, `wind_speed_10m`, `precipitation`, `uv_index`), computes the Two-Sample Kolmogorov-Smirnov statistic $D_{\text{KS}}$ ($p \le 0.01$, threshold $D_{\text{KS}} \ge 0.35$) and standardized mean shift $z = |\mu_{\text{live}} - \mu_{\text{ref}}| / \sigma_{\text{ref}}$ (threshold $z \ge 2.5$).
- **Model Drift:** Matches past Forecast Ledger entries by `target_timestamp` against verified actual observations. When at least `min_matched_observations = 3` exist, computes $\text{RMSE}_{\text{recent}} / \text{RMSE}_{\text{validation}}$ (threshold $> 1.35$). If actual observations for the 24h-ahead target timestamps are not yet available, records `status="insufficient_observations"` without fabricating future actuals.

---

## 7. Feature Store Logging

[phase4/ledger_store.py](file:///home/anwar/AgentWeather/phase4/ledger_store.py) persists three logs locally under `phase4_storage/` on every run and supports Hopsworks Feature Store insertion into three dedicated Feature Groups when remote writes are approved:
1. **Forecast Ledger:** `phase4_storage/forecast_ledger.jsonl` & `phase4_storage/shared_state.json` (proposed Hopsworks Feature Group: `forecast_ledger` v1).
2. **Agent Call Log & Failure Log:** `phase4_storage/agent_call_log.jsonl` & `phase4_storage/agent_failure_log.jsonl` (proposed Hopsworks Feature Group: `agent_call_log` v1).
3. **Drift Log:** `phase4_storage/drift_log.jsonl` (proposed Hopsworks Feature Group: `drift_log` v1).

---

## 8. Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `HOPSWORKS_API_KEY` | For remote Hopsworks access | Loaded from `.env` | Hopsworks API key for Feature Store and Model Registry |
| `GROQ_API_KEY` | Optional (fallback available) | `""` | Groq API key for LLM weather report generation |
| `GROQ_MODEL` | Optional | `llama-3.3-70b-versatile` | Groq chat completion model identifier |
| `AGENTWEATHER_ENABLE_REMOTE_WRITES` | Optional | `false` | Set to `true` only after approving creation/insertion into `forecast_ledger`, `agent_call_log`, and `drift_log` Feature Groups |
| `AGENTWEATHER_ENABLE_AUTO_RETRAIN` | Optional | `false` | Keeps drift-triggered retraining in safe request/schedule mode |

---

## 9. How to Execute and Test

### Run Unit & Integration Tests
```bash
/home/anwar/AgentWeather/venv/bin/python -m unittest discover -s tests -v
```

### Run the Phase 4 LangGraph Workflow (Local / Safe Mode)
```bash
# Daily run (generates forecasts, alerts, drift check, and news-style weather report)
/home/anwar/AgentWeather/venv/bin/python run_phase4_agents.py --run-type daily

# Hourly run (generates forecasts, alerts, drift check; runs weather report only if new alerts trigger)
/home/anwar/AgentWeather/venv/bin/python run_phase4_agents.py --run-type hourly
```

---

## 10. Known Limitations

1. **Future Observation Availability for Model Drift:** Because forecasts predict $T + 24\text{h}$, model drift evaluation for a newly generated forecast remains in `insufficient_observations` (`pending_evaluation_awaiting_actual_observations`) until actual observations at $T + 24\text{h}$ are ingested.
2. **AQI 168-Hour Lag Window on Short Live Buffers:** The live `weather_features` v2 window contains `103` hourly rows; when transforming in memory, `aqi_lag_168` uses backward/forward edge imputation across the available window while `aqi_lag_24` and `aqi_rolling_mean_24h` (the two lag/rolling features actually consumed by `aqi_lstm` v1) are fully observed across the final 79+ rows.
3. **Remote Feature Store Logging Gate:** Remote creation and writes to Hopsworks `forecast_ledger` v1, `agent_call_log` v1, and `drift_log` v1 are gated off by default pending explicit user approval.
