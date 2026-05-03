from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .references import normalize_name


def _build_mapping(pop_df: pd.DataFrame, keys: Iterable[str]) -> dict[tuple[str, ...], float]:
    grouped = (
        pop_df.dropna(subset=[*keys, "population"])
        .groupby(list(keys), as_index=False)["population"]
        .mean()
    )
    mapping: dict[tuple[str, ...], float] = {}
    for row in grouped.itertuples(index=False):
        key = tuple(getattr(row, k) for k in keys)
        mapping[key] = float(row.population)
    return mapping


def _apply_population_lookup(features: pd.DataFrame, pop_df: pd.DataFrame, keys: list[str], level: str) -> None:
    mapping = _build_mapping(pop_df, keys)
    lookup_keys = list(zip(*(features[key].tolist() for key in keys)))
    values = pd.Series([mapping.get(key) for key in lookup_keys], index=features.index)

    mask = features["population"].isna() & values.notna()
    if mask.any():
        features.loc[mask, "population"] = values[mask]
        features.loc[mask, "population_join_level"] = level


def build_feature_store(cleaned_events: pd.DataFrame, population_df: pd.DataFrame) -> pd.DataFrame:
    yearly = (
        cleaned_events.groupby(["year", "state", "district", "city", "crime_type"], as_index=False)
        .agg(total_crimes=("event_count", "sum"), severity_weight=("severity_weight", "mean"))
        .reset_index(drop=True)
    )

    for col in ("state", "district", "city"):
        yearly[col] = yearly[col].map(normalize_name)

    pop = population_df.copy()
    for col in ("state", "district", "city"):
        if col in pop.columns:
            pop[col] = pop[col].map(normalize_name)

    yearly["population"] = np.nan
    yearly["population_join_level"] = "unmatched"

    if "city" in pop.columns:
        city_keys = ["city"]
        if "state" in pop.columns:
            city_keys = ["state", "city"]
        _apply_population_lookup(yearly, pop, city_keys, "city")

    if "district" in pop.columns and "state" in pop.columns:
        _apply_population_lookup(yearly, pop, ["state", "district"], "district")

    if "state" in pop.columns:
        _apply_population_lookup(yearly, pop, ["state"], "state")

    if yearly["population"].isna().all():
        raise ValueError(
            "Population join failed for all rows. Check location keys and mapping quality in population data."
        )

    population_median = float(yearly["population"].median())
    if np.isnan(population_median) or population_median <= 0:
        population_median = 1.0

    yearly["population"] = yearly["population"].fillna(population_median)

    yearly = yearly.sort_values(["city", "crime_type", "year"]).reset_index(drop=True)
    group_keys = ["city", "crime_type"]

    yearly["growth_rate"] = (
        yearly.groupby(group_keys)["total_crimes"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    yearly["rolling_avg"] = (
        yearly.groupby(group_keys)["total_crimes"].transform(lambda s: s.rolling(window=3, min_periods=1).mean())
    )
    yearly["crime_per_100k"] = (yearly["total_crimes"] / yearly["population"]) * 100000.0

    return yearly
