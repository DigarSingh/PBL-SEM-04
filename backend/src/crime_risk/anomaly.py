from __future__ import annotations

import numpy as np
import pandas as pd


def detect_anomalies(feature_store: pd.DataFrame, z_threshold: float = 2.5) -> pd.DataFrame:
    ordered = feature_store.sort_values(["state", "city", "crime_type", "year"]).copy()

    group_keys = ["state", "city", "crime_type"]
    grouped = ordered.groupby(group_keys, sort=False)

    ordered["baseline_mean"] = grouped["total_crimes"].transform(
        lambda series: series.shift(1).rolling(window=3, min_periods=2).mean()
    )
    ordered["baseline_std"] = grouped["total_crimes"].transform(
        lambda series: series.shift(1).rolling(window=3, min_periods=2).std(ddof=0)
    )

    ordered["z_score"] = 0.0
    valid_std = ordered["baseline_std"].fillna(0) > 0
    ordered.loc[valid_std, "z_score"] = (
        (ordered.loc[valid_std, "total_crimes"] - ordered.loc[valid_std, "baseline_mean"])
        / ordered.loc[valid_std, "baseline_std"]
    )

    ordered["spike_ratio"] = np.where(
        ordered["baseline_mean"].fillna(0) > 0,
        ordered["total_crimes"] / ordered["baseline_mean"],
        0.0,
    )

    anomaly_mask = (
        (ordered["z_score"] >= z_threshold)
        | ((ordered["baseline_std"].fillna(0) == 0) & (ordered["spike_ratio"] >= 1.5))
    )

    anomalies = ordered[anomaly_mask].copy()
    keep = [
        "year",
        "state",
        "district",
        "city",
        "crime_type",
        "total_crimes",
        "baseline_mean",
        "baseline_std",
        "z_score",
        "spike_ratio",
    ]
    return anomalies[keep].sort_values(["z_score", "spike_ratio"], ascending=False).reset_index(drop=True)
