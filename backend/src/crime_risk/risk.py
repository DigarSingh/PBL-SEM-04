from __future__ import annotations

import numpy as np
import pandas as pd


def classify_risk(score: float) -> str:
    if score >= 70:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def apply_risk_scoring(df: pd.DataFrame) -> pd.DataFrame:
    scored = df.copy()
    scored["risk_score"] = (
        0.5 * scored["crime_per_100k"]
        + 0.3 * (scored["growth_rate"] * 100.0)
        + 0.2 * scored["rolling_avg"]
    )
    scored["risk_score"] = scored["risk_score"].clip(lower=0)
    scored["risk_level"] = scored["risk_score"].map(classify_risk)
    scored["trend"] = np.where(scored["growth_rate"] > 0, "up", np.where(scored["growth_rate"] < 0, "down", "flat"))
    return scored
