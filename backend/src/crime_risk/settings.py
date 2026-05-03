from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent
BACKEND_ROOT = SRC_ROOT.parent
WORKSPACE_ROOT = BACKEND_ROOT.parent

RAW_CRIME_PATH = WORKSPACE_ROOT / "Datasets" / "crime_dataset_india.csv"
RAW_POPULATION_PATH = WORKSPACE_ROOT / "population" / "india_population.csv"

CONFIG_DIR = BACKEND_ROOT / "config"
PROCESSED_DIR = BACKEND_ROOT / "data" / "processed"
INCOMING_DIR = BACKEND_ROOT / "data" / "incoming"
MODELS_DIR = BACKEND_ROOT / "models"
OUTPUTS_DIR = BACKEND_ROOT / "outputs"

CITY_MAPPING_PATH = CONFIG_DIR / "city_state_district_mapping.csv"
CITY_COORDINATES_PATH = CONFIG_DIR / "city_coordinates.csv"
SEVERITY_WEIGHTS_PATH = CONFIG_DIR / "severity_weights.json"

MODEL_PATH = MODELS_DIR / "crime_model.pkl"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.json"
ZONE_RISK_SCORES_PATH = OUTPUTS_DIR / "zone_risk_scores.json"
FUTURE_PREDICTIONS_PATH = OUTPUTS_DIR / "future_predictions.json"
MAP_PAYLOAD_PATH = OUTPUTS_DIR / "map_payload.json"
DASHBOARD_DATA_PATH = OUTPUTS_DIR / "dashboard_data.json"
ANOMALIES_PATH = OUTPUTS_DIR / "anomalies.json"
CLEANED_EVENTS_PATH = PROCESSED_DIR / "cleaned_crime_events.parquet"
FEATURE_STORE_PATH = PROCESSED_DIR / "feature_store.parquet"


def ensure_directories() -> None:
    for path in (PROCESSED_DIR, INCOMING_DIR, MODELS_DIR, OUTPUTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
