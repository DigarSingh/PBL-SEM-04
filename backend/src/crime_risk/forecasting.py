from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd

from .modeling import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _safe_growth(current: float, previous: float) -> float:
    if previous is None or previous == 0:
        return 0.0
    return float((current - previous) / previous)


def _iter_group_forecast(
    group_key: Dict[str, Any],
    history_totals: List[float],
    population: float,
    severity_weight: float,
    years: Iterable[int],
    model,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    totals = [float(v) for v in history_totals if pd.notna(v)]
    if not totals:
        totals = [0.0]

    for year in years:
        prev = totals[-1]
        prev2 = totals[-2] if len(totals) > 1 else prev
        rolling_avg = float(np.mean(totals[-3:]))
        growth_rate = _safe_growth(prev, prev2)
        prev_crime_per_100k = (prev / population) * 100000.0 if population > 0 else 0.0

        feature_row = {
            "state": group_key["state"],
            "district": group_key["district"],
            "city": group_key["city"],
            "crime_type": group_key["crime_type"],
            "year": int(year),
            "population": float(population),
            "crime_per_100k": float(prev_crime_per_100k),
            "growth_rate": float(growth_rate),
            "rolling_avg": float(rolling_avg),
            "severity_weight": float(severity_weight),
        }

        x_input = pd.DataFrame([feature_row])[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
        predicted_total = float(model.predict(x_input)[0])
        predicted_total = max(predicted_total, 0.0)

        predicted_growth = _safe_growth(predicted_total, prev)
        predicted_rolling = float(np.mean((totals + [predicted_total])[-3:]))
        predicted_crime_per_100k = (
            (predicted_total / population) * 100000.0 if population > 0 else 0.0
        )

        record = {
            "year": int(year),
            "state": group_key["state"],
            "district": group_key["district"],
            "city": group_key["city"],
            "crime_type": group_key["crime_type"],
            "predicted_total_crimes": predicted_total,
            "population": float(population),
            "severity_weight": float(severity_weight),
            "crime_per_100k": float(predicted_crime_per_100k),
            "growth_rate": float(predicted_growth),
            "rolling_avg": float(predicted_rolling),
        }
        records.append(record)
        totals.append(predicted_total)

    return records


def generate_future_predictions(
    feature_store: pd.DataFrame,
    model_bundle: Dict[str, Any],
    forecast_years: List[int] | None = None,
) -> pd.DataFrame:
    model = model_bundle["model"]

    if forecast_years is None:
        max_year = int(feature_store["year"].max())
        forecast_years = [max_year + 1, max_year + 2, max_year + 3]

    ordered = feature_store.sort_values(["state", "district", "city", "crime_type", "year"]).copy()

    results: List[Dict[str, Any]] = []

    for keys, group in ordered.groupby(["state", "district", "city", "crime_type"], sort=False):
        state, district, city, crime_type = keys

        history = group["total_crimes"].tolist()
        population = float(group["population"].iloc[-1])
        severity_weight = float(group["severity_weight"].iloc[-1])

        group_key = {
            "state": state,
            "district": district,
            "city": city,
            "crime_type": crime_type,
        }

        results.extend(
            _iter_group_forecast(
                group_key=group_key,
                history_totals=history,
                population=population,
                severity_weight=severity_weight,
                years=forecast_years,
                model=model,
            )
        )

    return pd.DataFrame(results)
