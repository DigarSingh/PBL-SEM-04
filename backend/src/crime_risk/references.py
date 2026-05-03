import json
from typing import Dict

import pandas as pd

from .settings import CITY_COORDINATES_PATH, CITY_MAPPING_PATH, SEVERITY_WEIGHTS_PATH


def normalize_name(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    return " ".join(text.split()).title()


def load_city_mapping() -> pd.DataFrame:
    mapping = pd.read_csv(CITY_MAPPING_PATH)
    mapping.columns = [c.strip().lower() for c in mapping.columns]

    expected = {"city", "state", "district"}
    missing = expected.difference(mapping.columns)
    if missing:
        raise ValueError(f"Missing required city mapping columns: {sorted(missing)}")

    mapping = mapping[["city", "state", "district"]].copy()
    mapping["city"] = mapping["city"].map(normalize_name)
    mapping["state"] = mapping["state"].map(normalize_name)
    mapping["district"] = mapping["district"].map(normalize_name)
    mapping = mapping.drop_duplicates(subset=["city"], keep="first")
    return mapping


def load_city_coordinates() -> pd.DataFrame:
    coords = pd.read_csv(CITY_COORDINATES_PATH)
    coords.columns = [c.strip().lower() for c in coords.columns]

    expected = {"city", "latitude", "longitude"}
    missing = expected.difference(coords.columns)
    if missing:
        raise ValueError(f"Missing required coordinate columns: {sorted(missing)}")

    coords = coords[["city", "latitude", "longitude"]].copy()
    coords["city"] = coords["city"].map(normalize_name)
    coords["latitude"] = pd.to_numeric(coords["latitude"], errors="coerce")
    coords["longitude"] = pd.to_numeric(coords["longitude"], errors="coerce")
    coords = coords.dropna(subset=["latitude", "longitude"]).drop_duplicates(subset=["city"])
    return coords


def load_severity_weights() -> Dict[str, float]:
    with open(SEVERITY_WEIGHTS_PATH, "r", encoding="utf-8") as fp:
        data = json.load(fp)

    weights: Dict[str, float] = {}
    for key, value in data.items():
        weights[str(key).strip().upper()] = float(value)
    return weights
