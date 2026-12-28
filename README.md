# AQI Forecast

AQI Forecast is a Python machine-learning project to forecast future daily Air
Quality Index (AQI) values across Delhi monitoring stations using historical
CPCB air-quality measurements. The AQI calculation methodology has not yet
been implemented; it must be selected, documented, and validated before AQI
values are derived from measurements.

## Initial technology stack

- Python, NumPy, and pandas for data handling
- scikit-learn for future baseline and forecasting models
- JupyterLab for exploratory analysis
- Matplotlib and Seaborn for analysis visualizations
- Streamlit as a possible dashboard framework

Dependencies are listed in `requirements.txt`. Install them in a project-local
virtual environment rather than globally.

## Proposed architecture

- `data/`: raw, processed, and external data, kept out of version control
- `notebooks/`: exploratory analysis and experiments
- `src/data/`: data ingestion and validation
- `src/features/`: feature engineering
- `src/models/`: model training and prediction code
- `src/evaluation/`: evaluation metrics and validation
- `dashboard/`: user-facing forecast dashboard
- `models/`: saved model artifacts, kept out of version control
- `reports/`: analysis outputs and project reports
- `tests/`: automated tests for data, features, models, and evaluation

## Development stages

1. Acquire and document CPCB data sources and define data-quality checks.
2. Select, implement, and validate the AQI calculation methodology.
3. Explore station coverage and time-series behavior; build reusable features.
4. Establish forecasting baselines, then train and evaluate suitable models.
5. Present forecasts and evaluation results in a dashboard and document limits.
