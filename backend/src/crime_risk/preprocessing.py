from __future__ import annotations

from typing import Dict

import pandas as pd

from .references import load_city_mapping, load_severity_weights, normalize_name

COLUMN_RENAME_MAP = {
    "Report Number": "report_number",
    "Date Reported": "date_reported",
    "Date of Occurrence": "date_of_occurrence",
    "Time of Occurrence": "time_of_occurrence",
    "City": "city",
    "Crime Code": "crime_code",
    "Crime Description": "crime_description",
    "Victim Age": "victim_age",
    "Victim Gender": "victim_gender",
    "Weapon Used": "weapon_used",
    "Crime Domain": "crime_domain",
    "Police Deployed": "police_deployed",
    "Case Closed": "case_closed",
    "Date Case Closed": "date_case_closed",
}


def parse_mixed_datetime(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()

    parse_day_first = pd.to_datetime(text, format="%d-%m-%Y %H:%M", errors="coerce")
    parse_month_first = pd.to_datetime(text, format="%m-%d-%Y %H:%M", errors="coerce")

    return parse_day_first.fillna(parse_month_first)


def clean_crime_events(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.rename(columns=COLUMN_RENAME_MAP).copy()

    for col in ("date_reported", "date_of_occurrence", "time_of_occurrence", "date_case_closed"):
        df[col] = parse_mixed_datetime(df[col])

    df["report_number"] = pd.to_numeric(df["report_number"], errors="coerce")
    df["victim_age"] = pd.to_numeric(df["victim_age"], errors="coerce")
    df["police_deployed"] = pd.to_numeric(df["police_deployed"], errors="coerce")

    df["city"] = df["city"].map(normalize_name)
    df["crime_type"] = df["crime_description"].astype(str).str.strip().str.upper()
    df["crime_domain"] = df["crime_domain"].astype(str).str.strip().str.title()
    df["victim_gender"] = (
        df["victim_gender"].astype(str).str.strip().str.upper().replace({"": "UNKNOWN", "X": "UNKNOWN"})
    )

    df["case_closed"] = df["case_closed"].astype(str).str.strip().str.lower().eq("yes")

    mapping = load_city_mapping()
    df = df.merge(mapping, on="city", how="left", validate="many_to_one")

    df["state"] = df["state"].fillna("Unknown")
    df["district"] = df["district"].fillna(df["city"])
    df["mapping_confidence"] = df["state"].ne("Unknown").map({True: "high", False: "low"})

    df["year"] = df["date_of_occurrence"].dt.year
    df["year"] = df["year"].fillna(df["date_reported"].dt.year)

    df = df.dropna(subset=["year", "city", "crime_type"]).copy()
    df["year"] = df["year"].astype(int)

    # Deduplicate by report id after normalization.
    df = df.sort_values("date_of_occurrence").drop_duplicates(subset=["report_number"], keep="first")

    severity_weights = load_severity_weights()
    df["severity_weight"] = df["crime_type"].map(severity_weights).fillna(2.0)

    df["event_count"] = 1

    keep_cols = [
        "report_number",
        "year",
        "state",
        "district",
        "city",
        "crime_type",
        "crime_domain",
        "severity_weight",
        "event_count",
        "date_of_occurrence",
        "date_reported",
        "time_of_occurrence",
        "date_case_closed",
        "victim_age",
        "victim_gender",
        "weapon_used",
        "police_deployed",
        "case_closed",
        "mapping_confidence",
    ]

    return df[keep_cols].reset_index(drop=True)


def build_quality_summary(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> Dict[str, float]:
    missing_occurrence = cleaned_df["date_of_occurrence"].isna().sum()
    unknown_state = cleaned_df["state"].eq("Unknown").sum()

    return {
        "raw_rows": int(len(raw_df)),
        "cleaned_rows": int(len(cleaned_df)),
        "dropped_rows": int(len(raw_df) - len(cleaned_df)),
        "missing_occurrence_dates": int(missing_occurrence),
        "unknown_state_rows": int(unknown_state),
        "year_min": int(cleaned_df["year"].min()),
        "year_max": int(cleaned_df["year"].max()),
    }
