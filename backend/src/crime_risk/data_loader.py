import re
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .references import normalize_name
from .settings import RAW_CRIME_PATH, RAW_POPULATION_PATH

REQUIRED_CRIME_COLUMNS = [
    "Report Number",
    "Date Reported",
    "Date of Occurrence",
    "Time of Occurrence",
    "City",
    "Crime Code",
    "Crime Description",
    "Victim Age",
    "Victim Gender",
    "Weapon Used",
    "Crime Domain",
    "Police Deployed",
    "Case Closed",
    "Date Case Closed",
]


def _normalize_column_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _resolve_column(columns: Dict[str, str], candidates: list[str]) -> Optional[str]:
    for candidate in candidates:
        key = _normalize_column_key(candidate)
        if key in columns:
            return columns[key]
    return None


def load_crime_data(path: Optional[Path] = None) -> pd.DataFrame:
    source = path or RAW_CRIME_PATH
    frame = pd.read_csv(source)

    missing = [col for col in REQUIRED_CRIME_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Crime dataset is missing required columns: {missing}")

    return frame


def load_population_data(path: Optional[Path] = None) -> pd.DataFrame:
    source = path or RAW_POPULATION_PATH

    try:
        if source.suffix.lower() == ".csv":
            raw = pd.read_csv(source)
        else:
            raw = pd.read_excel(source, engine="xlrd")
    except Exception as exc:
        raise RuntimeError(
            f"Unable to read population file {source}. "
            "Ensure the file exists and is not corrupted."
        ) from exc

    raw_columns = {_normalize_column_key(col): col for col in raw.columns}

    level_col = _resolve_column(raw_columns, ["level"])
    name_col = _resolve_column(raw_columns, ["name", "name of state", "name of district"])

    if level_col:
        level_values = raw[level_col].astype(str).str.strip().str.upper()
        allowed = {
            "STATE",
            "DISTRICT",
            "CITY",
            "TOWN",
            "VILLAGE",
            "SUBDISTRICT",
            "SUB DISTRICT",
        }
        level_mask = level_values.isin(allowed)
        if level_mask.any():
            raw = raw[level_mask].copy()
            raw_columns = {_normalize_column_key(col): col for col in raw.columns}

    state_col = _resolve_column(
        raw_columns,
        ["state", "state name", "state/ut", "state ut", "state_name", "st_name"],
    )
    district_col = _resolve_column(
        raw_columns,
        ["district", "district name", "district_name", "dist_name"],
    )
    city_col = _resolve_column(raw_columns, ["city", "city name", "town", "urban agglomeration"])
    population_col = _resolve_column(
        raw_columns,
        [
            "population",
            "total population",
            "total population person",
            "population_total",
            "persons",
            "tot_p",
        ],
    )
    year_col = _resolve_column(raw_columns, ["year", "census year", "population year", "census_year"])

    if not population_col:
        raise ValueError(
            "Population dataset does not contain a detectable population column. "
            "Please add a column like Population or Total Population."
        )

    if not state_col and not city_col and not district_col and not name_col:
        raise ValueError(
            "Population dataset needs at least one location key: state, district, or city."
        )

    frame = pd.DataFrame()
    if state_col:
        frame["state"] = raw[state_col].map(normalize_name)
    if district_col:
        frame["district"] = raw[district_col].map(normalize_name)
    if city_col:
        frame["city"] = raw[city_col].map(normalize_name)

    frame["population"] = pd.to_numeric(
        raw[population_col]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.extract(r"(-?\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )

    if year_col:
        frame["population_year"] = pd.to_numeric(raw[year_col], errors="coerce")

    if "state" not in frame.columns and name_col:
        if level_col and level_col in raw.columns:
            state_mask = raw[level_col].astype(str).str.strip().str.upper().eq("STATE")
            if state_mask.any():
                frame["state"] = raw[name_col].where(state_mask).map(normalize_name)
        if "state" not in frame.columns:
            frame["state"] = raw[name_col].map(normalize_name)

    if "district" not in frame.columns and name_col and level_col and level_col in raw.columns:
        district_mask = raw[level_col].astype(str).str.strip().str.upper().eq("DISTRICT")
        if district_mask.any():
            frame["district"] = raw[name_col].where(district_mask).map(normalize_name)

    frame = frame.dropna(subset=["population"]).copy()
    frame = frame[frame["population"] > 0].copy()

    for col in ("state", "district", "city"):
        if col in frame.columns:
            frame[col] = frame[col].fillna("").map(normalize_name)

    return frame.reset_index(drop=True)
