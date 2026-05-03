# Backend: Crime Risk ML and API

This backend handles data cleaning, population normalization, feature engineering, model training, forecasting, risk scoring, and API serving.

## Outputs

Running training generates:

- `backend/models/crime_model.pkl`
- `backend/outputs/model_metrics.json`
- `backend/outputs/zone_risk_scores.json`
- `backend/outputs/future_predictions.json`
- `backend/outputs/map_payload.json`
- `backend/outputs/dashboard_data.json`

## Setup

```powershell
Set-Location backend
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .\src)
```

## Train Pipeline

```powershell
python -m crime_risk train --forecast-years 2024,2025,2026
```

## Dynamic Update (Append + Retrain)

```powershell
python -m crime_risk update --new-data path\to\new_crime_rows.csv --forecast-years 2024,2025,2026
```

## Run API

```powershell
python -m crime_risk serve
```

API defaults to `http://127.0.0.1:8000`.

## Environment

Copy `.env.example` to `.env` and set values:

- `NEWS_API_KEY`
- `API_HOST`
- `API_PORT`
- `NEWS_CACHE_TTL_SECONDS`
