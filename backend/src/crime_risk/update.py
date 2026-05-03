from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .data_loader import REQUIRED_CRIME_COLUMNS, load_crime_data
from .pipeline import run_training_pipeline
from .settings import INCOMING_DIR, RAW_CRIME_PATH, ensure_directories


def append_new_data_and_retrain(
    new_data_path: Path,
    forecast_years: Optional[List[int]] = None,
) -> Dict[str, object]:
    ensure_directories()

    base = load_crime_data(RAW_CRIME_PATH)
    incoming = load_crime_data(new_data_path)

    missing = [col for col in REQUIRED_CRIME_COLUMNS if col not in incoming.columns]
    if missing:
        raise ValueError(f"Incoming data is missing required columns: {missing}")

    combined = pd.concat([base, incoming], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Report Number"], keep="last")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    combined_path = INCOMING_DIR / f"crime_dataset_combined_{timestamp}.csv"
    combined.to_csv(combined_path, index=False)

    result = run_training_pipeline(crime_path=combined_path, forecast_years=forecast_years)
    result["combined_dataset_path"] = str(combined_path)
    return result
