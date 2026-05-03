# AI Crime Risk Prediction and Geo-Visualization (India)

This workspace now contains an MVP implementation of an AI-based crime risk prediction system with dynamic retraining and a Next.js geo-dashboard.

## Project Structure

- `Datasets/crime_dataset_india.csv` - crime events dataset.
- `population/census.xls` - census population dataset.
- `backend/` - Python data pipeline, ML training, forecasting, risk scoring, and FastAPI endpoints.
- `web/` - Next.js + TypeScript + Leaflet dashboard.
- `notebooks/crime_data_processing.ipynb` - notebook for cleaning and feature engineering workflow.

## What Is Implemented

- Data cleaning and normalization pipeline.
- Population merge with schema-aware census parsing.
- Feature engineering:
  - `crime_per_100k`
  - `growth_rate`
  - `rolling_avg` (3-year)
  - severity weighting.
- Models:
  - Random Forest Regressor
  - XGBoost (selected in current run)
  - Linear Regression
- Evaluation metrics: MAE, RMSE, R2.
- Artifact generation:
  - `crime_model.pkl`
  - `zone_risk_scores.json`
  - `future_predictions.json`
- Dynamic update pipeline for appending new crime data and regenerating outputs.
- Next.js dashboard with:
  - state choropleth + city markers
  - tooltips
  - year/crime/state filters
  - prediction line chart
  - KPI cards
  - heatmap toggle
  - news section.

## Run Backend

```powershell
Set-Location backend
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .\src)
python -m crime_risk train --forecast-years 2024,2025,2026
python -m crime_risk serve
```

## Run Frontend

```powershell
Set-Location web
npm install
npm run dev
```

Open `http://localhost:3000`.

## News API

Create `web/.env.local` and/or `backend/.env` with:

```env
NEWS_API_KEY=your_news_api_key_here
```
