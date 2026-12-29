# AQI Forecast

AQI Forecast is a Python machine-learning project to forecast future daily Air
Quality Index (AQI) values across Delhi monitoring stations using historical
CPCB air-quality measurements. CPCB AQI calculation and leakage-free
next-day feature generation are implemented. The project also implements and
evaluates persistence, linear and ridge regression, Random Forest, tuned
XGBoost, and experimental residual-learning and two-stage forecasting
approaches. Production deployment and dashboard integration remain future
work.

## Initial technology stack

- Python, NumPy, and pandas for data handling
- scikit-learn for model training and evaluation
- JupyterLab for exploratory analysis
- Matplotlib and Seaborn for analysis visualizations
- Streamlit as a possible future dashboard framework

Dependencies are listed in `requirements.txt`. Install them in a project-local
virtual environment rather than globally.

## Proposed architecture

- `data/`: raw, processed, and external data, kept out of version control
- `notebooks/`: exploratory analysis and experiments
- `src/data/`: data ingestion and validation
- `src/features/`: CPCB AQI calculation and leakage-free forecasting features
- `src/models/`: model training and prediction code
- `src/evaluation/`: evaluation metrics and validation
- `dashboard/`: user-facing forecast dashboard
- `models/`: saved model artifacts, kept out of version control
- `reports/`: analysis outputs and project reports
- `tests/`: automated tests for data, features, models, and evaluation

## Development stages

1. Inspect CPCB data sources, ingest station measurements, and report quality.
2. Implement and document the CPCB AQI calculation methodology.
3. Build leakage-free station/date features for next-day AQI forecasts.
4. Establish baselines and train and evaluate forecasting models using
   chronological validation.
5. Future work: deploy a prediction service, integrate forecasts and evaluation
   results into a dashboard, and document operational limits.

## Feature engineering

Run the feature pipeline from the project root:

```bash
.venv/bin/python -m src.features.build_features
```

It reads the daily AQI and hourly observation Parquet datasets, writes
`data/processed/forecasting_dataset.parquet`, and records feature missingness
and leakage checks in `reports/feature_engineering_report.json`. Rows with
missing next-day AQI targets are retained and marked with `target_status`;
they are not suitable for supervised training until a target is available.
