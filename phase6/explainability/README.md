# AgentWeather Phase 6 — Model Explainability

This directory contains the standalone, read-only model explainability pipeline, dashboard-ready JSON/CSV outputs, high-resolution visualizations, and report for Phase 6 of **AgentWeather**.

## Directory Contents

- [run_explainability.py](run_explainability.py): Self-contained script that reconciles selected models against `multimetric_results/final_model_selection.json` and `multimetric_results/promotion_review.json`, loads existing Phase 1–5 model artifacts and datasets read-only, verifies numerical completeness/parity, and generates all tables, plots, and JSON outputs.
- [EXPLAINABILITY_REPORT.md](EXPLAINABILITY_REPORT.md): Concise, factual explainability report documenting model provenance, Rain probability selection reconciliation, global/local/temporal-lag explanations, Naive baseline transparency, and documented limitations (including the `wind_speed` `km/h` vs. `m/s` unit discrepancy).
- [explainability_summary.json](explainability_summary.json): Master machine-readable JSON payload designed for direct consumption by the Phase 6 web dashboard.
- `tables/`: `10` dashboard-ready CSV tables (global feature importances, LSTM 24-hour temporal lag profiles, latest Phase 4 local attributions, model provenance, and Naive baseline transparency).
- `plots/`: `9` high-resolution PNG visualizations covering all six brief metrics (eight sub-targets).

## How to Run

Execute from the repository root using the project virtual environment (with `-B` to avoid creating `__pycache__`):

```bash
venv/bin/python -B phase6/explainability/run_explainability.py
```

- **CPU runtime:** ~40–50 seconds on CPU-only hardware (`RANDOM_SEED = 42`).
- **No network access, API keys, or Hopsworks writes required.**
- **Zero new dependencies:** Uses only already-installed `tensorflow`, `keras`, `scikit-learn`, `statsmodels`, `joblib`, `numpy`, `pandas`, and `matplotlib` (with read-only `site.getusersitepackages()` fallback and `MPLCONFIGDIR=/tmp/agentweather_mplconfig`, matching `phase6/eda/run_eda.py`).
- **Read-only on Phases 1–5:** Does not retrain models or modify any existing artifacts, preprocessing pickles, datasets, workflows, or Phase 1–5 code.
