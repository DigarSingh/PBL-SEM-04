from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .news import fetch_india_crime_news
from .pipeline import run_training_pipeline
from .modeling import load_model_bundle
import pandas as pd
from .settings import (
    ANOMALIES_PATH,
    BACKEND_ROOT,
    DASHBOARD_DATA_PATH,
    FUTURE_PREDICTIONS_PATH,
    MAP_PAYLOAD_PATH,
    METRICS_PATH,
    OUTPUTS_DIR,
    ZONE_RISK_SCORES_PATH,
    CITY_COORDINATES_PATH,
)
from .update import append_new_data_and_retrain

load_dotenv(BACKEND_ROOT / ".env")

logger = logging.getLogger("crime_risk.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")

app = FastAPI(title="India Crime Risk API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Startup: load model & encoders once ──────────────────────────────

_MODEL = None
_ENCODERS: Dict[str, Dict[str, int]] = {}


def _get_model():
    """Load and cache the trained RandomForest model."""
    global _MODEL
    if _MODEL is None:
        model_path = OUTPUTS_DIR / "crime_model.pkl"
        if not model_path.exists():
            from .settings import MODEL_PATH
            model_path = MODEL_PATH
        logger.info("Loading model from %s", model_path)
        _MODEL = joblib.load(model_path)
        if hasattr(_MODEL, "feature_names_in_"):
            logger.info("Model features: %s", list(_MODEL.feature_names_in_))
        if hasattr(_MODEL, "n_features_in_"):
            logger.info("Model expects %d features", _MODEL.n_features_in_)
    return _MODEL


def _get_encoders() -> Dict[str, Dict[str, int]]:
    """Load and cache the label-encoder mappings."""
    global _ENCODERS
    if not _ENCODERS:
        encoders_path = OUTPUTS_DIR / "encoders.json"
        if encoders_path.exists():
            with open(encoders_path, "r", encoding="utf-8") as f:
                _ENCODERS = json.load(f)
            logger.info(
                "Encoders loaded — states: %d, districts: %d, crimes: %d",
                len(_ENCODERS.get("state", {})),
                len(_ENCODERS.get("district", {})),
                len(_ENCODERS.get("crime", {})),
            )
        else:
            logger.warning("encoders.json not found at %s", encoders_path)
    return _ENCODERS


class RetrainRequest(BaseModel):
    new_data_path: Optional[str] = None
    forecast_years: Optional[List[int]] = None

class PredictRequest(BaseModel):
    state: str
    district: str
    population: float
    previous_crime: float
    crime_type: Optional[str] = None

class PredictResponse(BaseModel):
    predicted_crime: float
    crime_per_100k: float
    risk_score: float
    risk_level: str

def _read_json_file(path: Path, fallback: Any) -> Any:
    if not path.exists():
        return fallback
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/risk-zones")
def risk_zones() -> Any:
    return _read_json_file(ZONE_RISK_SCORES_PATH, [])


@app.get("/api/predictions")
def predictions() -> Any:
    return _read_json_file(FUTURE_PREDICTIONS_PATH, {"forecast_years": [], "records": []})


@app.get("/api/map")
def map_payload() -> Any:
    return _read_json_file(MAP_PAYLOAD_PATH, {"states": [], "cities": []})


@app.get("/api/dashboard-data")
def dashboard_data() -> Any:
    return _read_json_file(
        DASHBOARD_DATA_PATH,
        {"records": [], "available_years": [], "available_states": [], "available_crime_types": []},
    )


@app.get("/api/anomalies")
def anomalies() -> Any:
    return _read_json_file(ANOMALIES_PATH, [])


@app.get("/api/metrics")
def metrics() -> Dict[str, Any]:
    base_metrics = _read_json_file(METRICS_PATH, {})
    zones = _read_json_file(ZONE_RISK_SCORES_PATH, [])

    if not zones:
        return {
            "total_crimes": 0,
            "highest_risk_state": None,
            "safest_region": None,
            "trend_summary": {"up": 0, "down": 0, "flat": 0},
            "model": base_metrics,
        }

    total_crimes = sum(float(z.get("total_crimes", 0)) for z in zones)
    highest = max(zones, key=lambda z: float(z.get("risk_score", 0)))
    safest = min(zones, key=lambda z: float(z.get("risk_score", 0)))

    trend_summary = {
        "up": sum(1 for z in zones if z.get("trend") == "up"),
        "down": sum(1 for z in zones if z.get("trend") == "down"),
        "flat": sum(1 for z in zones if z.get("trend") == "flat"),
    }

    return {
        "total_crimes": total_crimes,
        "highest_risk_state": highest.get("state"),
        "safest_region": safest.get("city"),
        "trend_summary": trend_summary,
        "model": base_metrics,
    }


@app.get("/api/news")
def news() -> Dict[str, Any]:
    try:
        items = fetch_india_crime_news()
        return {"items": items, "count": len(items)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"News API request failed: {exc}")


@app.post("/api/retrain")
def retrain(request: RetrainRequest) -> Dict[str, Any]:
    try:
        if request.new_data_path:
            result = append_new_data_and_retrain(
                new_data_path=Path(request.new_data_path),
                forecast_years=request.forecast_years,
            )
        else:
            result = run_training_pipeline(forecast_years=request.forecast_years)
        return {"status": "ok", "result": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retraining failed: {exc}")


@app.post("/predict", response_model=PredictResponse)
@app.post("/api/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Predict future crime count for a given location.

    MODEL TRAINING CONTEXT (from notebook analysis):
      - Dataset has ~40,160 individual crime reports across 29 Indian cities.
      - Total_Crimes = count of reports per (City, Crime_Type, Year) → range 1–36.
      - crime_per_100k = Total_Crimes / India_total_pop * 100,000 → range ~0.00007–0.0026.
      - The model predicts crime_per_100k (using India's 1.38B population as denominator).
      - lag1_growth_rate is in percentage points (range -90 to +1200).
      - lag1_total_crimes range: 1–36;  lag3_avg_total_crimes range: 1–29.

    CONVERSION:
      The user provides city-level previous_crime. We scale it into the model's
      training range, get a predicted rate, then scale back up to produce a
      city-level crime estimate the user can understand.
    """
    try:
        model = _get_model()
        encoders = _get_encoders()

        # ── 1. Derive the city key from the district input ────────────
        city_key = request.district.strip().lower()
        logger.info("Incoming request — state=%s, district=%s → city_key=%s",
                     request.state, request.district, city_key)

        # ── 2. Encode categorical features ────────────────────────────
        state_enc = encoders.get("state", {}).get(city_key, 0)
        dist_enc = encoders.get("district", {}).get(city_key, 0)

        crime_type = (request.crime_type or "BURGLARY").strip().upper()
        crime_enc = encoders.get("crime", {}).get(crime_type, 0)

        logger.info("Encodings — state_enc=%d, dist_enc=%d, crime_enc=%d (crime_type=%s)",
                     state_enc, dist_enc, crime_enc, crime_type)

        # ── 3. Feature engineering ────────────────────────────────────
        city_population = max(request.population, 1.0)
        user_previous_crime = max(request.previous_crime, 0.0)

        # The model was trained on India's national population
        INDIA_POP = 1_380_004_385.0

        # The model's lag features used Total_Crimes per (City, CrimeType, Year),
        # which ranged from 1-36 in the training data.
        # The user's "previous_crime" is their city-level estimate.
        # We scale it: city_rate_per_100k → what the model's training scale expects.
        #
        # In training: Total_Crimes ~ individual reports per city per crime type per year
        # Typical city had ~5-15 reports per crime type per year.
        # The user's previous_crime is the total across all crime types for the city.
        # We divide by ~21 crime types to approximate per-type, then clamp to training range.
        N_CRIME_TYPES = 21
        per_type_crime = user_previous_crime / N_CRIME_TYPES
        # Clamp to training range [1, 36] to stay within model's learned domain
        lag1_total = max(min(per_type_crime, 36.0), 1.0)
        lag3_avg = lag1_total  # single-point estimate

        # Growth rate: 5% (5 percentage points) — a moderate default
        lag1_growth_rate = 5.0

        # ── 4. Build feature DataFrame ────────────────────────────────
        data = {
            "Year": [2026],
            "lag1_total_crimes": [lag1_total],
            "lag1_growth_rate": [lag1_growth_rate],
            "lag3_avg_total_crimes": [lag3_avg],
            "Crime_Type_enc": [crime_enc],
            "State_enc": [state_enc],
            "District_enc": [dist_enc],
        }
        df = pd.DataFrame(data)

        logger.info("Model input:\n%s", df.to_string(index=False))

        # ── 5. Predict ────────────────────────────────────────────────
        # Model output = crime_per_100k (relative to India's total population)
        pred_rate = float(model.predict(df)[0])
        pred_rate = max(pred_rate, 0.0)

        # Convert model's national-rate back to absolute crime count,
        # then scale from India-level to city-level.
        # pred_total_national = pred_rate * INDIA_POP / 100_000  (total crimes nationally at this rate)
        # City share ≈ city_pop / INDIA_POP
        # → pred_city_crimes = pred_rate * city_population / 100_000  ← same formula but cleaner
        #
        # BUT: the rate was trained on individual city data counted against India's pop.
        # So the actual city-level crime count ≈ pred_rate * INDIA_POP / 100_000
        # (because that's what Total_Crimes was in training).
        pred_per_type_crimes = pred_rate * INDIA_POP / 100_000.0

        # Scale back up to all crime types for the city
        predicted_crime = pred_per_type_crimes * N_CRIME_TYPES
        predicted_crime = max(predicted_crime, 0.0)

        # Also compute a meaningful per-100k rate for the CITY
        city_crime_per_100k = (predicted_crime / city_population) * 100_000.0

        logger.info("Model output: pred_rate=%.6f → per_type=%.2f → total=%.2f, "
                     "city_crime_per_100k=%.2f",
                     pred_rate, pred_per_type_crimes, predicted_crime, city_crime_per_100k)

        # ── 6. Risk scoring ───────────────────────────────────────────
        risk_score = (
            0.5 * city_crime_per_100k
            + 0.3 * lag1_growth_rate
            + 0.2 * (user_previous_crime / city_population * 100_000.0)
        )
        risk_score = max(risk_score, 0.0)

        if risk_score >= 70:
            risk_level = "High"
        elif risk_score >= 40:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        logger.info("Output — predicted_crime=%.2f, city_crime_per_100k=%.2f, "
                     "risk_score=%.2f, risk_level=%s",
                     predicted_crime, city_crime_per_100k, risk_score, risk_level)

        return PredictResponse(
            predicted_crime=predicted_crime,
            crime_per_100k=city_crime_per_100k,
            risk_score=risk_score,
            risk_level=risk_level,
        )

    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


@app.get("/")
def root() -> Dict[str, str]:
    return {
        "message": "India Crime Risk API",
        "docs": "/docs",
        "retrain": "/api/retrain",
    }

# Mock mapping for demo coordinates (since mock data doesn't have exact lat/long)
# India roughly: Lat 8.0 to 37.0 N, Lng 68.0 to 97.0 E
STATE_COORDS = {
    "Maharashtra": (19.7515, 75.7139),
    "Delhi": (28.7041, 77.1025),
    "Karnataka": (15.3173, 75.7139),
    "Gujarat": (22.2587, 71.1924),
    "Tamil Nadu": (11.1271, 78.6569),
    "Uttar Pradesh": (26.8467, 80.9462),
    "Sikkim": (27.5330, 88.5122)
}

_MOCK_ZONES_CACHE = []

@app.get("/zones")
def get_zones() -> List[Dict[str, Any]]:
    global _MOCK_ZONES_CACHE
    if _MOCK_ZONES_CACHE:
        return _MOCK_ZONES_CACHE
        
    zones = []
    
    # Read the real zone scores
    real_data = _read_json_file(ZONE_RISK_SCORES_PATH, [])
    
    if not real_data:
        return []
    
    # Read city coordinates mapping
    city_coords = {}
    if CITY_COORDINATES_PATH.exists():
        import csv
        with open(CITY_COORDINATES_PATH, "r", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                city_name = row.get("city", "").strip().title()
                if city_name:
                    try:
                        city_coords[city_name] = (float(row.get("latitude", 0)), float(row.get("longitude", 0)))
                    except ValueError:
                        pass
    
    for item in real_data:
        state = str(item.get("State", "")).title()
        dist = str(item.get("District", "")).title()
        
        if dist in city_coords:
            base_lat, base_lng = city_coords[dist]
            lat = base_lat + random.uniform(-0.01, 0.01)
            lng = base_lng + random.uniform(-0.01, 0.01)
        else:
            base_lat, base_lng = STATE_COORDS.get(state, (20.5937, 78.9629))
            
            # Provide fixed pseudo-random offsets for coordinates per district
            offset_lat = (((hash(dist) % 100) / 100.0) - 0.5) * 2.0
            offset_lng = (((hash(dist + "lng") % 100) / 100.0) - 0.5) * 2.0
            lat = base_lat + offset_lat
            lng = base_lng + offset_lng
                
        zones.append({
            "state": state,
            "district": dist,
            "lat": lat,
            "lng": lng,
            "risk_score": float(item.get("risk_score", 0)),
            "risk_level": item.get("risk_level", "Low")
        })
        
    _MOCK_ZONES_CACHE = zones
    return _MOCK_ZONES_CACHE

_MOCK_HEATMAP_CACHE = []

@app.get("/heatmap")
def get_heatmap() -> List[Dict[str, float]]:
    global _MOCK_HEATMAP_CACHE
    if _MOCK_HEATMAP_CACHE:
        return _MOCK_HEATMAP_CACHE
        
    heatmap_data = []
    zones = get_zones()
    
    # Generate some heatmap points around the zones
    for zone in zones:
        intensity = zone["risk_score"] / 100.0
        
        # Center point
        heatmap_data.append({
            "lat": zone["lat"],
            "lng": zone["lng"],
            "intensity": intensity
        })
        
        # Generate some clustered points around high risk zones
        if zone["risk_level"] == "High" or zone["risk_level"] == "Medium":
            for _ in range(5):
                heatmap_data.append({
                    "lat": zone["lat"] + random.uniform(-0.1, 0.1),
                    "lng": zone["lng"] + random.uniform(-0.1, 0.1),
                    "intensity": intensity * random.uniform(0.5, 0.9)
                })
                
    _MOCK_HEATMAP_CACHE = heatmap_data
    return _MOCK_HEATMAP_CACHE
