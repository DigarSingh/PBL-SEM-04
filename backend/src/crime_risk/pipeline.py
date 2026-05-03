from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .anomaly import detect_anomalies
from .data_loader import load_crime_data, load_population_data
from .features import build_feature_store
from .forecasting import generate_future_predictions
from .modeling import save_model_bundle, train_models
from .preprocessing import build_quality_summary, clean_crime_events
from .references import load_city_coordinates
from .risk import apply_risk_scoring, classify_risk
from .serialization import to_json_compatible
from .settings import (
    ANOMALIES_PATH,
    CLEANED_EVENTS_PATH,
    DASHBOARD_DATA_PATH,
    FEATURE_STORE_PATH,
    FUTURE_PREDICTIONS_PATH,
    MAP_PAYLOAD_PATH,
    METRICS_PATH,
    MODEL_PATH,
    ZONE_RISK_SCORES_PATH,
    ensure_directories,
)


def _write_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(to_json_compatible(payload), fp, ensure_ascii=False, indent=2)


def _build_zone_risk_scores(scored_features: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    latest_year = int(scored_features["year"].max())
    latest = scored_features[scored_features["year"] == latest_year].copy()

    zone = (
        latest.groupby(["state", "district", "city"], as_index=False)
        .agg(
            year=("year", "max"),
            total_crimes=("total_crimes", "sum"),
            crime_per_100k=("crime_per_100k", "mean"),
            growth_rate=("growth_rate", "mean"),
            rolling_avg=("rolling_avg", "mean"),
            risk_score=("risk_score", "mean"),
        )
        .sort_values("risk_score", ascending=False)
    )

    if not predictions.empty:
        next_year = int(predictions["year"].min())
        next_pred = (
            predictions[predictions["year"] == next_year]
            .groupby(["state", "district", "city"], as_index=False)["predicted_total_crimes"]
            .sum()
            .rename(columns={"predicted_total_crimes": "predicted_next_year_crime"})
        )
        zone = zone.merge(next_pred, on=["state", "district", "city"], how="left")
    else:
        zone["predicted_next_year_crime"] = 0.0

    zone["predicted_next_year_crime"] = zone["predicted_next_year_crime"].fillna(0.0)
    zone["risk_level"] = zone["risk_score"].map(classify_risk)
    zone["trend"] = zone["growth_rate"].map(lambda x: "up" if x > 0 else ("down" if x < 0 else "flat"))

    return zone


def _build_map_payload(zone_scores: pd.DataFrame) -> Dict[str, Any]:
    state_summary = (
        zone_scores.groupby("state", as_index=False)
        .agg(
            total_crimes=("total_crimes", "sum"),
            risk_score=("risk_score", "mean"),
            predicted_next_year_crime=("predicted_next_year_crime", "sum"),
        )
        .sort_values("risk_score", ascending=False)
    )
    state_summary["risk_level"] = state_summary["risk_score"].map(classify_risk)
    state_summary["color"] = state_summary["risk_level"].map(
        {"High": "#d73027", "Medium": "#fdae61", "Low": "#1a9850"}
    )

    coords = load_city_coordinates()
    city_markers = zone_scores.merge(coords, on="city", how="left")
    city_markers = city_markers.dropna(subset=["latitude", "longitude"])

    return {
        "states": state_summary.to_dict(orient="records"),
        "cities": city_markers.to_dict(orient="records"),
    }


def _build_prediction_payload(predictions: pd.DataFrame) -> Dict[str, Any]:
    if predictions.empty:
        return {"forecast_years": [], "records": [], "city_year_summary": []}

    year_summary = (
        predictions.groupby(["year", "city"], as_index=False)["predicted_total_crimes"].sum().sort_values(["city", "year"])
    )

    return {
        "forecast_years": sorted(predictions["year"].unique().tolist()),
        "records": predictions.to_dict(orient="records"),
        "city_year_summary": year_summary.to_dict(orient="records"),
    }


def _build_dashboard_payload(scored_features: pd.DataFrame) -> Dict[str, Any]:
    records = scored_features.sort_values(["year", "state", "city", "crime_type"]).to_dict(orient="records")
    return {
        "records": records,
        "available_years": sorted(scored_features["year"].dropna().astype(int).unique().tolist()),
        "available_states": sorted(scored_features["state"].dropna().astype(str).unique().tolist()),
        "available_crime_types": sorted(
            scored_features["crime_type"].dropna().astype(str).unique().tolist()
        ),
    }


def run_training_pipeline(
    crime_path: Optional[Path] = None,
    forecast_years: Optional[List[int]] = None,
) -> Dict[str, Any]:
    ensure_directories()

    raw_crime = load_crime_data(crime_path)
    population = load_population_data()

    cleaned_events = clean_crime_events(raw_crime)
    quality_summary = build_quality_summary(raw_crime, cleaned_events)

    feature_store = build_feature_store(cleaned_events, population)
    scored_feature_store = apply_risk_scoring(feature_store)
    anomalies = detect_anomalies(scored_feature_store)

    model_bundle = train_models(scored_feature_store)
    save_model_bundle(model_bundle, MODEL_PATH)

    future_predictions = generate_future_predictions(scored_feature_store, model_bundle, forecast_years)
    if not future_predictions.empty:
        future_predictions = apply_risk_scoring(future_predictions)

    zone_scores = _build_zone_risk_scores(scored_feature_store, future_predictions)
    map_payload = _build_map_payload(zone_scores)
    prediction_payload = _build_prediction_payload(future_predictions)
    dashboard_payload = _build_dashboard_payload(scored_feature_store)

    # Parquet may require optional backend engines; write CSV fallback when unavailable.
    try:
        cleaned_events.to_parquet(CLEANED_EVENTS_PATH, index=False)
    except Exception:
        cleaned_events.to_csv(CLEANED_EVENTS_PATH.with_suffix(".csv"), index=False)

    try:
        scored_feature_store.to_parquet(FEATURE_STORE_PATH, index=False)
    except Exception:
        scored_feature_store.to_csv(FEATURE_STORE_PATH.with_suffix(".csv"), index=False)

    _write_json(
        METRICS_PATH,
        {
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "model_name": model_bundle["model_name"],
            "model_metrics": model_bundle["metrics"],
            "split_info": model_bundle["split_info"],
            "quality_summary": quality_summary,
        },
    )
    _write_json(ZONE_RISK_SCORES_PATH, zone_scores.to_dict(orient="records"))
    _write_json(FUTURE_PREDICTIONS_PATH, prediction_payload)
    _write_json(MAP_PAYLOAD_PATH, map_payload)
    _write_json(DASHBOARD_DATA_PATH, dashboard_payload)
    _write_json(ANOMALIES_PATH, anomalies.to_dict(orient="records"))

    return {
        "model_path": str(MODEL_PATH),
        "metrics_path": str(METRICS_PATH),
        "zone_risk_scores_path": str(ZONE_RISK_SCORES_PATH),
        "future_predictions_path": str(FUTURE_PREDICTIONS_PATH),
        "map_payload_path": str(MAP_PAYLOAD_PATH),
        "dashboard_data_path": str(DASHBOARD_DATA_PATH),
        "anomalies_path": str(ANOMALIES_PATH),
        "quality_summary": quality_summary,
        "selected_model": model_bundle["model_name"],
    }
