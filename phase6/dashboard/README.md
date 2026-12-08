# AgentWeather Phase 6 — Monitoring & Analytics Dashboard

A dark-themed, strictly read-only Streamlit analytics dashboard for **AgentWeather** (Karachi 24-hour multi-metric weather and air-quality forecasting with a LangGraph agentic reasoning layer).

## Directory Contents

- [app.py](app.py) — Streamlit entrypoint, sidebar navigation, tiered TTL caching, and error boundaries.
- [data_loader.py](data_loader.py) — Pure-Python read-only repository data loaders with graceful missing/empty-file handling.
- [charts.py](charts.py) — Dark-themed interactive Plotly chart builders (forecast outlook, polar wind compass, live/historical time series, explainability bars/heatmaps, dual-threshold drift charts).
- [styles.py](styles.py) — Scoped commercial dark-theme CSS, SVG/CSS AgentWeather brand mark, hairline metric strips, LangGraph pipeline flow strip, and briefing card helpers.
- [.streamlit/config.toml](.streamlit/config.toml) — Script-level Streamlit dark-theme palette and typography configuration (ensures native dark widgets, tables, and sidebar without touching the repository root).
- [sections.py](sections.py) — Modular renderers for all six dashboard sections.
- [requirements.txt](requirements.txt) — Isolated dashboard dependencies for local setup and Streamlit Community Cloud deployment.

---

## Dashboard Sections

1. **Overview** — Latest 24-hour forecast KPI cards for all six project metrics (eight sub-targets: AQI, Temperature, Humidity, Precipitation mm, Rain Probability %, UV Index, Wind Speed, Wind Direction), interactive multi-metric comparison & polar wind compass, active hazard alert status, and a news-style weather report card (using `shared_state.json`, or the most recent recorded `weather_report_agent` response in `agent_call_log.jsonl` when an hourly run skipped regeneration).
2. **Forecast Analytics** — Per-metric interactive time-series view of recent live observations (`merged_data.csv`) + 24-hour forecast horizon, toggleable holdout historical archive context (May–Dec 2025), validation model comparison table, explicit separation of **Precipitation (mm)** and **Rain Probability (%)**, and transparent **Naive 24-hour persistence** baseline callouts.
3. **Explainability** — Reuses all precomputed [Phase 6 Explainability](../explainability/EXPLAINABILITY_REPORT.md) outputs: model provenance, AQI LSTM Integrated Gradients & 24-hour temporal lag heatmap, Temperature & Humidity verified exact linear SARIMAX contributions, Rain Probability Random Forest **Saabas tree-path attribution (explicitly labeled as NOT exact TreeSHAP)** & PR-AUC permutation importance, Wind Direction LSTM `sin`/`cos` Integrated Gradients & circular angular sensitivity, and Naive persistence transparency.
4. **EDA** — Reuses [Phase 6 EDA](../eda/EDA_REPORT.md) statistics and displays all ten precomputed EDA plots covering missing values (`precipitation_probability` 44.11% leading nulls), distributions & outliers, 2023–2025 time series, seasonality/diurnal patterns, circular wind roses, training-only correlations, and 24-hour purged train/test split integrity.
5. **Agent Activity** — Read-only view of Phase 4 local operational logs (`shared_state.json`, `forecast_ledger.jsonl`, `agent_call_log.jsonl`, `agent_failure_log.jsonl`), LangGraph node statuses, active alerts, prompt/response inspection for LLM calls & deterministic fallbacks, and filterable forecast ledger history.
6. **Drift Monitoring** — Read-only telemetry from `drift_log.jsonl` and `shared_state.json`, clearly separating recorded drift events (`drift_detected == True`) from evaluated non-triggered checks, visualizing both KS statistics (`0.35` threshold) and mean `|z-score shift|` (`2.50` threshold), and distinguishing `score = null` (`insufficient_observations` awaiting verified 24h actuals) from `0.0`.

---

## Data Sources (Repository-Relative, Read-Only)

All paths are resolved portably from the repository root (`Path(__file__).resolve().parents[2]`):

| Source Path | Role | Optional / Degradation Behavior |
|---|---|---|
| `phase4_storage/shared_state.json` | Latest forecast snapshot, alerts, node statuses, drift flags | Falls back to newest run in `forecast_ledger.jsonl` or shows clean empty state |
| `phase4_storage/forecast_ledger.jsonl` | Historical Phase 4 forecast log | Empty-state notice if missing/empty |
| `phase4_storage/agent_call_log.jsonl` & `agent_failure_log.jsonl` | LLM calls, fallback responses, latency, errors | Empty-state notice if missing/empty |
| `phase4_storage/drift_log.jsonl` | Recorded data-drift and model-drift checks | Empty-state notice if missing/empty |
| `merged_data.csv` | Recent 103-hour live observation window | Overview & Analytics degrade cleanly to forecast metadata |
| `multi_metric_testing_data.csv`, `testing_data.csv`, `historical_auxiliary_data.csv` | Optional historical holdout context in Forecast Analytics | Optional; chart skipped cleanly with info notice if omitted |
| `multimetric_results/final_model_selection.json`, `promotion_review.json`, `final_validation_comparison.csv` | Authoritative model selection & validation scores | Gracefully falls back to forecast entry metadata |
| `phase6/explainability/` (`explainability_summary.json`, `tables/`, `plots/`) | Precomputed Phase 6 Explainability outputs | Section-level notice if missing |
| `phase6/eda/` (`eda_summary.json`, `plots/`) | Precomputed Phase 6 EDA outputs (all 10 plots) | Section-level notice if missing |

---

## Local Execution

Because the project's core pipeline `venv` does not bundle Streamlit or Plotly, install `phase6/dashboard/requirements.txt` into a dedicated dashboard virtual environment (without modifying root `requirements.txt`):

```bash
python3 -m venv .venv-dashboard
source .venv-dashboard/bin/activate
pip install -r phase6/dashboard/requirements.txt
streamlit run phase6/dashboard/app.py
```

- **Local snapshot mode (no credentials required):** If `HOPSWORKS_API_KEY` is not set, the dashboard automatically loads local `phase4_storage/*.json(l)` files with zero external network calls.
- **Optional Hopsworks read-only mode:** Export `HOPSWORKS_API_KEY` (and optionally `HOPSWORKS_PROJECT`) in your shell or add them to an untracked local `.streamlit/secrets.toml` to retrieve `forecast_ledger` v1, `agent_call_log` v1, and `drift_log` v1 read-only from Hopsworks Feature Store. If Hopsworks is unreachable or the SDK is absent, the dashboard automatically falls back to local `phase4_storage/` files and shows a visible fallback banner.

---

## Deployment to Streamlit Community Cloud (Free Tier)

1. Push the repository (including `phase6/dashboard/`, `phase6/eda/`, `phase6/explainability/`, `phase4_storage/`, `multimetric_results/`, and `merged_data.csv`) to GitHub. **Never commit `.streamlit/secrets.toml` or any API keys.**
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Configure the deployment:
   - **Repository:** `<your-github-username>/AgentWeather`
   - **Branch:** `main` (or your Phase 6 branch)
   - **Main file path:** `phase6/dashboard/app.py`
   - **Advanced settings → Python version:** `3.10` (matches `hopsworks[python]==5.2.3` validated in `requirements-ci.txt`).
   - **Secrets (optional — enables live read-only Hopsworks Feature Store telemetry):**
     ```toml
     HOPSWORKS_API_KEY = "your_hopsworks_api_key"
     # Optional if your account has multiple projects:
     # HOPSWORKS_PROJECT = "your_hopsworks_project_name"
     ```
     Leave Secrets empty to run strictly from repository local JSONL snapshots.
4. **Dependencies resolution:** Streamlit Community Cloud automatically detects `phase6/dashboard/requirements.txt` alongside `app.py` (when `Main file path` is `phase6/dashboard/app.py`). Root `requirements.txt` and `requirements-ci.txt` do not need to be modified.
5. **Optional large CSVs:** The dashboard remains fully functional even if large optional historical CSVs (`testing_data.csv`, `multi_metric_testing_data.csv`, `historical_auxiliary_data.csv`) are omitted or Git-ignored; only `phase4_storage/`, `merged_data.csv`, `multimetric_results/`, `phase6/eda/`, and `phase6/explainability/` are needed for full core functionality.

---

## Caching Policy

- **Hopsworks read-only operational bundle** (`forecast_ledger` v1, `agent_call_log` v1, `drift_log` v1): `@st.cache_data(ttl=120)` plus a sidebar **Refresh operational data** button.
- **Local operational files** (`phase4_storage/*` and `merged_data.csv`): `@st.cache_data(ttl=30)` so mutable runtime files are never cached indefinitely.
- **Static historical & Phase 6 precomputed artifacts** (`phase6/eda/`, `phase6/explainability/`, `multimetric_results/`, holdout CSVs): `@st.cache_data(ttl=300)`.

---

## Known Limitations & Read-Only Security Guarantees

- **Strictly Read-Only Integration:** Remote Hopsworks retrieval uses `get_feature_group(...)` and `.read()` exclusively — it never calls `insert()`, `get_or_create_feature_group()`, model training, drift detection, or LLM APIs, and never prints or displays API keys.
- **Reconstructed Remote State:** Hopsworks stores `forecast_ledger` v1, `agent_call_log` v1, and `drift_log` v1, but does not have a dedicated `shared_state` or `alerts` Feature Group. When reading from Hopsworks, the latest forecast state is reconstructed chronologically from the newest `run_id` without fabricating `alerts`, `node_statuses`, `run_type`, or `retrain_triggered` (labeled `Unavailable` / `local-only`).
- **Hourly Weather Report Behavior:** Phase 4 hourly runs with no new alerts set `shared_state.json["weather_report"] = ""` (`SKIPPED_HOURLY_NO_NEW_ALERT`). In that case, Overview surfaces the latest recorded `weather_report_agent` output from `agent_call_log` with an explicit provenance label rather than fabricating a report.
- **Wind-Speed Unit Difference (Documented Without Modifying Phase 4):** Live OpenWeatherMap `wind_speed` (`merged_data.csv`) is in `m/s` (mean `3.74 m/s`), while historical Open-Meteo `wind_speed_10m` is in `km/h` (test mean `11.08 km/h`). Units are explicitly labeled on all views and noted in Drift Monitoring and Explainability.
- **Rain Probability Attribution Method:** Rain probability RF local/global contributions use **Saabas tree-path attribution** (exact additive per-prediction path decomposition, **not** exact TreeSHAP) paired with PR-AUC permutation importance.
- **Zero vs. Unavailable:** Genuine zero readings (`0.00 mm` dry hour, `0.00` night UV) are formatted numerically, while missing/unrecorded fields (e.g., `model_drift` `score: null` awaiting 24h actuals) are explicitly labeled `Unavailable`.
