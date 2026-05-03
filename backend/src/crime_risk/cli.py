from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

import uvicorn
from dotenv import load_dotenv

from .api import app
from .pipeline import run_training_pipeline
from .settings import BACKEND_ROOT
from .update import append_new_data_and_retrain


def _parse_years(raw: Optional[str]) -> Optional[List[int]]:
    if not raw:
        return None
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Crime risk prediction pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    train_cmd = sub.add_parser("train", help="Run the training pipeline")
    train_cmd.add_argument("--crime-path", type=str, default=None)
    train_cmd.add_argument("--forecast-years", type=str, default=None)

    update_cmd = sub.add_parser("update", help="Append new data and retrain")
    update_cmd.add_argument("--new-data", type=str, required=True)
    update_cmd.add_argument("--forecast-years", type=str, default=None)

    serve_cmd = sub.add_parser("serve", help="Run FastAPI server")
    serve_cmd.add_argument("--host", type=str, default=None)
    serve_cmd.add_argument("--port", type=int, default=None)

    args = parser.parse_args()

    if args.command == "train":
        forecast_years = _parse_years(args.forecast_years)
        crime_path = Path(args.crime_path) if args.crime_path else None
        result = run_training_pipeline(crime_path=crime_path, forecast_years=forecast_years)
        print(json.dumps(result, indent=2))
        return

    if args.command == "update":
        forecast_years = _parse_years(args.forecast_years)
        result = append_new_data_and_retrain(Path(args.new_data), forecast_years)
        print(json.dumps(result, indent=2))
        return

    if args.command == "serve":
        load_dotenv(BACKEND_ROOT / ".env")
        host = args.host or os.getenv("API_HOST", "127.0.0.1")
        port = args.port or int(os.getenv("API_PORT", "8000"))
        uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
