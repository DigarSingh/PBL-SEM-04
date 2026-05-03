from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .settings import MODEL_PATH

CATEGORICAL_FEATURES = ["state", "district", "city", "crime_type"]
NUMERIC_FEATURES = ["year", "population", "crime_per_100k", "growth_rate", "rolling_avg", "severity_weight"]
TARGET_COLUMN = "total_crimes"


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def _build_estimators(random_state: int = 42) -> Dict[str, Any]:
    estimators: Dict[str, Any] = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            max_depth=18,
            min_samples_leaf=2,
        ),
    }

    try:
        from xgboost import XGBRegressor

        estimators["xgboost"] = XGBRegressor(
            n_estimators=350,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=-1,
        )
    except Exception:
        # Fallback keeps training path operational if xgboost is unavailable.
        from sklearn.ensemble import ExtraTreesRegressor

        estimators["xgboost_fallback"] = ExtraTreesRegressor(
            n_estimators=400,
            random_state=random_state,
            n_jobs=-1,
        )

    return estimators


def _temporal_split(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    years = sorted(data["year"].dropna().astype(int).unique().tolist())

    if len(years) >= 2:
        test_year = years[-1]
        train = data[data["year"] < test_year].copy()
        test = data[data["year"] == test_year].copy()
        if not train.empty and not test.empty:
            return train, test, {"mode": "temporal", "test_year": int(test_year)}

    train, test = train_test_split(data, test_size=0.2, random_state=42)
    return train.copy(), test.copy(), {"mode": "random", "test_size": 0.2}


def _evaluate(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if len(y_true) > 1:
        r2 = float(r2_score(y_true, y_pred))
    else:
        r2 = float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2}


def train_models(feature_store: pd.DataFrame, random_state: int = 42) -> Dict[str, Any]:
    train, test, split_info = _temporal_split(feature_store)

    x_train = train[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y_train = train[TARGET_COLUMN]
    x_test = test[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y_test = test[TARGET_COLUMN]

    estimators = _build_estimators(random_state=random_state)

    metrics: Dict[str, Dict[str, float]] = {}
    fitted_models: Dict[str, Pipeline] = {}

    for name, estimator in estimators.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("model", estimator),
            ]
        )

        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        metrics[name] = _evaluate(y_test, predictions)
        fitted_models[name] = pipeline

    best_model_name = min(metrics.keys(), key=lambda key: metrics[key]["rmse"])
    best_model = fitted_models[best_model_name]

    # Refit best model on full feature store for final forecasting quality.
    best_model.fit(feature_store[CATEGORICAL_FEATURES + NUMERIC_FEATURES], feature_store[TARGET_COLUMN])

    model_bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "metrics": metrics,
        "split_info": split_info,
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "features": {
            "categorical": CATEGORICAL_FEATURES,
            "numeric": NUMERIC_FEATURES,
            "target": TARGET_COLUMN,
        },
    }
    return model_bundle


def save_model_bundle(model_bundle: Dict[str, Any], path=MODEL_PATH) -> None:
    joblib.dump(model_bundle, path)


def load_model_bundle(path=MODEL_PATH) -> Dict[str, Any]:
    return joblib.load(path)
