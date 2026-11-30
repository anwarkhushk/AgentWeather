import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_ARTIFACTS_DIR = PROJECT_ROOT / "registry_artifacts"
MULTIMETRIC_RESULTS_DIR = PROJECT_ROOT / "multimetric_results"
PHASE4_STORAGE_DIR = PROJECT_ROOT / "phase4_storage"

FINAL_MODEL_SELECTION_PATH = MULTIMETRIC_RESULTS_DIR / "final_model_selection.json"
PROMOTION_REVIEW_PATH = MULTIMETRIC_RESULTS_DIR / "promotion_review.json"
RAIN_CANDIDATE_METADATA_PATH = MULTIMETRIC_RESULTS_DIR / "rain_classifier_monsoon_candidate.json"

LIVE_FEATURES_FG_NAME = "weather_features"
LIVE_FEATURES_FG_VERSION = 2

HISTORICAL_AQI_FG_NAME = "historical_aqi_features"
HISTORICAL_AQI_FG_VERSION = 1

HISTORICAL_MULTIMETRIC_FG_NAME = "historical_multimetric_features"
HISTORICAL_MULTIMETRIC_FG_VERSION = 1

# Designated Feature Store logging Feature Groups (remote creation/insertion is
# disabled by default until explicitly approved by the user).
FORECAST_LEDGER_FG_NAME = "forecast_ledger"
FORECAST_LEDGER_FG_VERSION = 1

AGENT_CALL_LOG_FG_NAME = "agent_call_log"
AGENT_CALL_LOG_FG_VERSION = 1

DRIFT_LOG_FG_NAME = "drift_log"
DRIFT_LOG_FG_VERSION = 1

ENABLE_REMOTE_FEATURE_STORE_WRITES = (
    os.getenv("AGENTWEATHER_ENABLE_REMOTE_WRITES", "false").strip().lower() == "true"
)

ENABLE_AUTO_RETRAIN_EXECUTION = (
    os.getenv("AGENTWEATHER_ENABLE_AUTO_RETRAIN", "false").strip().lower() == "true"
)

# Groq LLM configuration (optional; deterministic fallback used if unset/unavailable)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
GROQ_API_URL = os.getenv(
    "GROQ_API_URL", "https://api.groq.com/openai/v1/chat/completions"
).strip()
GROQ_TIMEOUT_SECONDS = int(os.getenv("GROQ_TIMEOUT_SECONDS", "20"))
GROQ_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "1"))

FORECAST_HORIZON_HOURS = 24
LSTM_SEQUENCE_LENGTH = 24

# Exact model feature lists from Phase 3 training and registry metadata
AQI_LSTM_FEATURES = [
    "us_aqi",
    "pm2_5",
    "pm10",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "aqi_lag_24",
    "aqi_rolling_mean_24h",
]

WEATHER_SARIMAX_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "wind_speed_10m",
    "precipitation",
    "uv_index",
    "wind_direction_sin",
    "wind_direction_cos",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

MULTIMETRIC_19_FEATURES = [
    "us_aqi",
    "pm2_5",
    "pm10",
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "uv_index",
    "wind_direction_sin",
    "wind_direction_cos",
    "hour",
    "day_of_week",
    "month",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

# Validation RMSE baseline values from Phase 3 for model drift comparison
PHASE3_VALIDATION_BASELINES = {
    "AQI": 17.6329,
    "Temperature": 1.1173993238640132,
    "Humidity": 13.906492860987983,
    "Precipitation": 0.003791852478573859,
    "UV": 0.1203278531172296,
    "Wind speed": 3.459113137089234,
    "Wind direction": 0.4228265817621486,
    "Rain probability": 0.21476239703305788,
}

# Configurable hazard alert thresholds with documented domain sources.
# Note: The project brief specifies "Fixed rules check the forecast for hazards
# in any of the six metrics" without prescribing numerical cutoffs; these
# defaults are sourced from standard public-health and meteorological references.
DEFAULT_ALERT_THRESHOLDS = {
    "AQI": {
        "unit": "US AQI",
        "source": "US EPA Air Quality Index Breakpoints (40 CFR Part 58, Appendix G)",
        "levels": [
            {
                "severity": "hazardous",
                "min_value": 301.0,
                "reason": "Hazardous air quality (US AQI >= 301); emergency health conditions.",
                "actions": {
                    "general_public": "Avoid all outdoor physical activity and remain indoors with filtered air.",
                    "sensitive_groups": "Remain strictly indoors, keep rescue medications accessible, and seek medical advice if symptomatic.",
                    "outdoor_workers": "Suspend non-essential outdoor work; require certified N95/P100 respiratory protection for emergency tasks.",
                },
            },
            {
                "severity": "very_unhealthy",
                "min_value": 201.0,
                "reason": "Very Unhealthy air quality (US AQI 201-300); health alert for all populations.",
                "actions": {
                    "general_public": "Avoid prolonged or heavy outdoor exertion and reschedule outdoor activities.",
                    "sensitive_groups": "Avoid all outdoor physical activity and stay indoors with windows closed.",
                    "outdoor_workers": "Minimize heavy outdoor exertion, rotate shifts indoors, and use N95 respiratory protection.",
                },
            },
            {
                "severity": "unhealthy",
                "min_value": 151.0,
                "reason": "Unhealthy air quality (US AQI 151-200); increased likelihood of respiratory effects.",
                "actions": {
                    "general_public": "Reduce prolonged or heavy outdoor exertion and take more indoor breaks.",
                    "sensitive_groups": "Avoid prolonged or heavy outdoor exertion; stay indoors when possible.",
                    "outdoor_workers": "Increase rest breaks in clean-air shelters and wear particulate masks during dusty tasks.",
                },
            },
            {
                "severity": "unhealthy_for_sensitive_groups",
                "min_value": 101.0,
                "reason": "Unhealthy for Sensitive Groups (US AQI 101-150).",
                "actions": {
                    "general_public": "Unusually sensitive individuals should consider reducing prolonged outdoor exertion.",
                    "sensitive_groups": "Reduce prolonged or heavy outdoor exertion and monitor respiratory symptoms.",
                    "outdoor_workers": "Workers with asthma or cardiovascular conditions should use protective masks and take frequent breaks.",
                },
            },
        ],
    },
    "Temperature": {
        "unit": "°C",
        "source": "Pakistan Meteorological Department (PMD) & WMO Karachi Heatwave Advisory Guidelines",
        "levels": [
            {
                "severity": "extreme_heat",
                "min_value": 40.0,
                "reason": "Extreme heat hazard (Temperature >= 40.0 °C); high risk of heatstroke.",
                "actions": {
                    "general_public": "Avoid direct sun exposure between 11:00 and 16:00, hydrate frequently, and check on vulnerable neighbors.",
                    "sensitive_groups": "Stay in cooled indoor spaces, drink oral rehydration fluids, and watch for dizziness or heat exhaustion.",
                    "outdoor_workers": "Enforce mandatory shaded rest/hydration breaks every 30-45 minutes and shift heavy labor to early morning.",
                },
            },
            {
                "severity": "high_heat",
                "min_value": 35.0,
                "reason": "High heat advisory (Temperature >= 35.0 °C); elevated heat stress in coastal humidity.",
                "actions": {
                    "general_public": "Drink plenty of water, wear light breathable clothing, and limit strenuous midday exercise.",
                    "sensitive_groups": "Limit midday outdoor exposure and stay well hydrated.",
                    "outdoor_workers": "Provide cool drinking water at worksites and schedule regular shaded rest intervals.",
                },
            },
            {
                "severity": "low_temperature",
                "max_value": 10.0,
                "reason": "Unseasonably cold weather advisory for Karachi (Temperature <= 10.0 °C).",
                "actions": {
                    "general_public": "Wear layered warm clothing during night and early morning hours.",
                    "sensitive_groups": "Keep elderly individuals, infants, and asthma patients warm indoors.",
                    "outdoor_workers": "Use windproof outer layers during night and dawn shifts.",
                },
            },
        ],
    },
    "Precipitation": {
        "unit": "mm",
        "source": "WMO & NDMA Pakistan Urban Flooding / Rainfall Intensity Thresholds",
        "levels": [
            {
                "severity": "heavy_rain",
                "min_value": 10.0,
                "reason": "Heavy rainfall hazard (Precipitation >= 10.0 mm); potential urban waterlogging.",
                "actions": {
                    "general_public": "Avoid low-lying underpasses, stay clear of downed power lines, and allow extra travel time.",
                    "sensitive_groups": "Remain indoors during heavy downpours and ensure backup power for medical devices.",
                    "outdoor_workers": "Halt elevated, crane, or live-electrical outdoor work and secure drainage around job sites.",
                },
            },
            {
                "severity": "moderate_rain",
                "min_value": 2.5,
                "reason": "Moderate rainfall advisory (Precipitation >= 2.5 mm); wet roads and reduced visibility.",
                "actions": {
                    "general_public": "Carry rain gear and drive cautiously on slick roads.",
                    "sensitive_groups": "Use caution on wet walkways to prevent slips and falls.",
                    "outdoor_workers": "Use waterproof PPE, protect electrical tools from moisture, and monitor slippery surfaces.",
                },
            },
        ],
    },
    "Rain probability": {
        "unit": "probability",
        "source": "Phase 3 Monsoon Holdout Validation Threshold (0.15) & High-Confidence Rain Advisory (0.60)",
        "levels": [
            {
                "severity": "high_rain_likelihood",
                "min_value": 0.60,
                "reason": "High probability of rain (>= 60%); strong likelihood of wet conditions in 24 hours.",
                "actions": {
                    "general_public": "Plan indoor alternatives for outdoor events and carry rain protection.",
                    "sensitive_groups": "Avoid travel during peak rain windows to minimize exposure and slip hazards.",
                    "outdoor_workers": "Cover moisture-sensitive materials, inspect site drainage, and prepare rain gear.",
                },
            },
            {
                "severity": "rain_watch",
                "min_value": 0.15,
                "reason": "Rain occurrence watch (probability >= 15%, crossing Phase 3 validated monsoon threshold).",
                "actions": {
                    "general_public": "Keep an umbrella handy and monitor updated hourly forecasts.",
                    "sensitive_groups": "Plan errands with shelter access in case of passing showers.",
                    "outdoor_workers": "Keep tarpaulins and rain covers ready for exposed equipment.",
                },
            },
        ],
    },
    "Humidity": {
        "unit": "%",
        "source": "NOAA / OSHA Thermal Comfort & High-Humidity Heat Stress Guidelines",
        "levels": [
            {
                "severity": "very_high_humidity",
                "min_value": 85.0,
                "reason": "Oppressive humidity (>= 85%); severely reduces evaporative cooling and elevates heat index.",
                "actions": {
                    "general_public": "Stay in ventilated or air-conditioned spaces and hydrate steadily.",
                    "sensitive_groups": "Monitor for shortness of breath, mold/allergen triggers, and heat exhaustion.",
                    "outdoor_workers": "Reduce physical pacing, increase hydration with electrolytes, and watch for heat cramps.",
                },
            },
            {
                "severity": "very_low_humidity",
                "max_value": 20.0,
                "reason": "Very dry air advisory (Humidity <= 20%); increased dehydration and dust irritation.",
                "actions": {
                    "general_public": "Increase water intake and use skin/eye protection against dry dusty air.",
                    "sensitive_groups": "Use indoor humidification and nasal saline to prevent airway irritation.",
                    "outdoor_workers": "Drink water every 20-30 minutes and wear protective eyewear against dust.",
                },
            },
        ],
    },
    "UV": {
        "unit": "UV Index",
        "source": "WHO / WMO Global Solar UV Index Guide",
        "levels": [
            {
                "severity": "extreme_uv",
                "min_value": 11.0,
                "reason": "Extreme UV radiation (UV Index >= 11); unprotected skin can burn in minutes.",
                "actions": {
                    "general_public": "Avoid midday sun exposure, seek shade, and apply broad-spectrum SPF 30+ sunscreen.",
                    "sensitive_groups": "Keep children, fair-skinned individuals, and photosensitive patients out of direct sunlight.",
                    "outdoor_workers": "Mandate UV-blocking sunglasses, wide-brimmed headgear, long sleeves, and shaded work structures.",
                },
            },
            {
                "severity": "very_high_uv",
                "min_value": 8.0,
                "reason": "Very High UV radiation (UV Index 8-10); extra sun protection required.",
                "actions": {
                    "general_public": "Minimize sun exposure between 10:00 and 16:00 and use SPF 30+ sunscreen and sunglasses.",
                    "sensitive_groups": "Stay in shaded areas during midday hours and wear sun-protective clothing.",
                    "outdoor_workers": "Reapply sunscreen every 2 hours and wear UV-protective clothing and hats.",
                },
            },
            {
                "severity": "high_uv",
                "min_value": 6.0,
                "reason": "High UV radiation (UV Index 6-7); protection against sun damage needed.",
                "actions": {
                    "general_public": "Wear sunglasses, a hat, and SPF 30+ sunscreen during midday hours.",
                    "sensitive_groups": "Seek shade during midday hours and cover exposed skin.",
                    "outdoor_workers": "Use sun hats, UV-rated eyewear, and sunscreen during daytime shifts.",
                },
            },
        ],
    },
    "Wind speed": {
        "unit": "m/s",
        "source": "WMO Beaufort Wind Scale (Strong Breeze >= 10.8 m/s, Gale >= 17.2 m/s)",
        "levels": [
            {
                "severity": "gale_wind",
                "min_value": 17.2,
                "reason": "Gale-force wind hazard (Wind speed >= 17.2 m/s); structural and debris risk.",
                "actions": {
                    "general_public": "Stay indoors away from loose signage, trees, and coastal waves; avoid high-profile vehicle travel.",
                    "sensitive_groups": "Remain indoors with windows closed to avoid windborne dust and debris.",
                    "outdoor_workers": "Immediately suspend all scaffolding, crane, roof, and marine operations.",
                },
            },
            {
                "severity": "strong_wind",
                "min_value": 10.8,
                "reason": "Strong breeze advisory (Wind speed >= 10.8 m/s); gusty conditions and blowing dust.",
                "actions": {
                    "general_public": "Secure loose balcony or outdoor items and use caution while driving.",
                    "sensitive_groups": "Wear dust masks/eyewear outdoors as strong winds resuspend particulate matter.",
                    "outdoor_workers": "Secure loose construction materials, use fall protection, and exercise caution on ladders.",
                },
            },
        ],
    },
    "Wind direction": {
        "unit": "degrees",
        "source": "Karachi Regional Synoptic Meteorology (Continental NE/N Dust Transport Sector 0°-75° when coupled with elevated wind/AQI)",
        "levels": [
            {
                "severity": "continental_dust_corridor",
                "sector_min_deg": 0.0,
                "sector_max_deg": 75.0,
                "min_wind_speed_ms": 8.0,
                "reason": "Strong continental N/NE wind flow (0°-75° with wind >= 8.0 m/s) associated with inland dust transport.",
                "actions": {
                    "general_public": "Keep north/east-facing windows closed during gusty periods to reduce indoor dust.",
                    "sensitive_groups": "Limit outdoor exposure during continental dust inflows and use air filtration.",
                    "outdoor_workers": "Wear wrap-around goggles and particulate masks against windblown dust.",
                },
            }
        ],
    },
}

# Configurable Data Drift and Model Drift thresholds
DEFAULT_DRIFT_CONFIG = {
    "data_drift": {
        "method": "two_sample_ks_and_zscore",
        "ks_statistic_threshold": 0.35,
        "ks_pvalue_threshold": 0.01,
        "zscore_threshold": 2.5,
        "features_to_monitor": [
            "us_aqi",
            "pm2_5",
            "pm10",
            "temperature_2m",
            "relative_humidity_2m",
            "pressure_msl",
            "wind_speed_10m",
            "precipitation",
            "uv_index",
        ],
    },
    "model_drift": {
        "method": "recent_rmse_to_validation_rmse_ratio",
        "rmse_ratio_threshold": 1.35,
        "min_matched_observations": 3,
        "lookback_window_records": 48,
    },
}
