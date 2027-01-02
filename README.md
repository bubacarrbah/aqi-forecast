# AQI Forecast | Delhi Air Intelligence

Historical, one-day-ahead air-quality forecasting for Delhi monitoring stations.
The application serves the packaged Candidate 03 XGBoost model through FastAPI
and presents its forecasts, data-quality checks, and evaluation evidence in a
Streamlit dashboard.

> **Scope:** this is a historical research and demonstration application, not
> an official CPCB service. The saved hourly dataset ends at **2026-09-30
> 23:00 IST**. Automatic live CPCB ingestion is not implemented.

## Purpose

Delhi air quality changes quickly, while station coverage and pollutant
availability are uneven. This project builds and evaluates next-calendar-day
station AQI forecasts from historical observations, while making eligibility,
data limitations, and evaluation cohort definitions visible. Historical
forecasts are reconstructed from observations available at the selected
forecast origin; they are not archived real-time forecasts.

## Capabilities

- Historical daily AQI and next-day forecasting across the stations present in
  the configured dataset.
- Candidate 03, the frozen XGBoost model with its exact ordered set of 41
  predictors and checked model manifest.
- Historical forecast reconstruction using the 23:00 Asia/Kolkata origin
  cutoff.
- Station eligibility, source-data quality, and stale-dataset checks.
- Successful forecast persistence, history filtering, CSV export, and actual
  AQI matching when valid target observations become available.
- Observation-based Scenario Explorer and a separate advanced manual
  41-feature prediction form.
- Shared-cohort model evaluation and SHAP-based model-behavior summaries.

## Screenshots

Screenshots have not yet been captured for this release. These named
placeholders identify the views to add after deployment; they are not image
assets.

| View | Screenshot |
| --- | --- |
| Overview | _Screenshot placeholder — Overview_ |
| Forecasts and station eligibility | _Screenshot placeholder — Forecasts_ |
| Scenario Explorer | _Screenshot placeholder — Scenario Explorer_ |
| Model evaluation | _Screenshot placeholder — Model Insights_ |

## Architecture

The Streamlit process calls FastAPI over HTTP. It does not load model artifacts
or connect to SQLite. The API owns observation access, feature construction,
eligibility checks, inference, and forecast-history persistence. Historical
forecast reconstruction uses the same saved-observation provider and serving
path as automatic forecasts.

```mermaid
flowchart LR
    Visitor[User browser] --> Dashboard[Streamlit dashboard]
    Dashboard <-->|HTTP requests and JSON responses| API[FastAPI backend]

    subgraph Backend[FastAPI process]
        API --> Routes[API routes]
        Routes --> Provider[Historical observation provider]
        Routes --> Service[Candidate 03 prediction service]
        Service --> Builder[Live feature builder]
        Builder --> Eligibility[Eligibility validation]
        Service --> Model[Candidate 03 XGBoost model]
        Routes --> Repository[Forecast repository]
    end

    Provider --> Dataset[(Prepared historical station observations)]
    Artifact[(Model JSON and manifest)] --> Model
    Repository --> SQLite[(SQLite forecast history)]
```

### Prediction workflow

```mermaid
flowchart TD
    Start[Select station and forecast origin] --> Request[Dashboard sends API request]
    Request --> Data[Load station observations through 23:00 IST cutoff]
    Data --> Availability{Required source context available?}
    Availability -- No --> Explain[Return unavailable or ineligible reason]
    Availability -- Yes --> Features[Build ordered Candidate 03 feature row]
    Features --> Checks[Check station eligibility and feature contract]
    Checks --> Eligible{Eligible for this forecast path?}
    Eligible -- No --> Explain
    Eligible -- Yes --> Inference[Run Candidate 03 inference]
    Inference --> Output[Return next-calendar-day AQI estimate]
    Output --> Persist{Successful automatic forecast request?}
    Persist -- Yes --> Save[Persist forecast and provenance in SQLite]
    Persist -- No --> Display[Display estimate without automatic persistence]
    Save --> Display
```

The model contract contains exactly 41 ordered predictors. Advanced manual
inputs must provide all 41 finite values. For observation-based forecasting,
the existing model and eligibility behavior is retained; missing predictor
values are not silently imputed by this application.

### Model development and evaluation workflow

```mermaid
flowchart LR
    Archive[Historical station-year observations] --> Ingest[Validate and ingest hourly records]
    Ingest --> AQI[CPCB-method daily AQI processing]
    AQI --> Engineer[Leakage-aware station/date feature engineering]
    Engineer --> Split[Chronological train, validation, and test partitions]
    Split --> Search[Temporal cross-validation and hyperparameter search]
    Search --> Candidate[Freeze Candidate 03 configuration and 41-feature order]
    Candidate --> Evaluate[Evaluate predictions on aligned station/date cohorts]
    Candidate --> Explain[SHAP model-behavior analysis]
    Evaluate --> Reports[Versioned reports and dashboard evidence]
    Explain --> Reports
```

Candidate 03 was trained on 2018–2023 origins. Hyperparameter selection used
chronological folds, and the 2024 validation period was examined during model
selection; it is **not an untouched holdout**. The wider project also includes
2025 test and 2026 forward-period data audits, but the headline table below is
the recorded shared 2024 validation cohort.

## Technology stack

- **Python 3.12** for the application, data pipeline, and model tooling.
- **pandas, NumPy, and PyArrow** for observation processing and Parquet data.
- **scikit-learn and XGBoost** for model construction, evaluation, and inference.
- **FastAPI, Pydantic, and Uvicorn** for the HTTP API and model-serving process.
- **Streamlit** for the dashboard; **Plotly** and Streamlit charts for
  visualization.
- **SHAP** for model-behavior analysis.
- **SQLite** for single-instance forecast history.
- **pytest** for automated regression and methodology tests.

## Dataset and provenance

The local prepared hourly dataset contains **3,636,360 observations** from 37
station IDs, spanning **2010-01-01 00:00 through 2026-09-30 23:00 IST**. Source
records retain station and agency labels (including CPCB, DPCC, and IITM in the
ingestion report). The source archive and prepared Parquet files are excluded
from Git; a clean clone does not contain them.

The daily AQI calculation follows the CPCB National Air Quality Index
methodology documented in the repository report: rolling pollutant windows,
published breakpoints, the minimum pollutant-subindex requirements, and the
maximum valid pollutant sub-index. Invalid and missing concentrations are not
imputed. Source attribution and the CPCB calculation references are recorded
in `reports/aqi_calculation_report.json`. Verify the applicable source-data
redistribution terms before publishing or redistributing the underlying data.

To prepare local data from an available source archive:

```bash
.venv/bin/python -m src.data.ingest --archive /path/to/source-archive.zip
.venv/bin/python -m src.features.aqi
.venv/bin/python -m src.features.build_features
```

The API reads prepared hourly observations from
`data/processed/hourly_observations.parquet` by default, or from the file or
directory configured by `AQI_OBSERVATIONS_PATH`. It does not ingest CPCB data
automatically.

## Model evaluation

The following results are from the repository's shared 2024 validation
evaluation, with **12,337 aligned station/date observations for every model**.
The full valid-target dataset contained 12,567 rows; 230 rows were excluded
from the shared comparison because a current-day AQI was unavailable for the
persistence baseline. Metrics below are from the shared cohort, not a mixture
of cohort sizes.

| Model | MAE (AQI points) | RMSE (AQI points) | R² |
| --- | ---: | ---: | ---: |
| Candidate 03 tuned XGBoost | 38.665 | 54.120 | 0.8222 |
| Experimental Random Forest | 38.899 | 54.512 | 0.8196 |
| Fixed experimental XGBoost | 39.526 | 55.038 | 0.8161 |
| Baseline Random Forest | 39.556 | 55.111 | 0.8156 |
| Linear Regression | 40.197 | 56.757 | 0.8045 |
| Persistence | 40.534 | 61.834 | 0.7679 |

The source is `reports/xgboost_tuning_2024_evaluation.json`; the dashboard
loads this saved evidence and does not recompute the benchmark. On the report's
severe-event shared cohort (1,015 observations), Candidate 03 had MAE 80.711
and mean signed error −80.678 AQI points (`prediction - actual`), indicating
substantial severe-event underprediction.

MAE measures mean absolute error, RMSE penalizes larger errors more heavily,
and R² measures explained variance relative to the cohort mean. These are
historical results, not a guarantee of future performance or a public-health
warning service.

## Limitations and scientific considerations

- The data ends on 30 September 2026. The application must not be interpreted
  as providing current live measurements or forecasts.
- Automatic live CPCB ingestion is not implemented.
- Historical forecasts are reconstructions from the saved historical
  observations available up to the selected origin, not forecasts captured
  live at that historical time.
- Station eligibility and source completeness can make station/origin
  combinations unavailable. Missing source data is not filled with arbitrary
  values.
- Scenario predictions are model estimates, not guaranteed real-world
  intervention outcomes. The model does not establish causal effects.
- SHAP values describe model behavior for the analyzed inputs; they are not
  causal explanations of air quality.
- Severe-event underprediction remains material, as shown by the severe-cohort
  error above. Use caution for high-AQI decisions.
- Forecasts are point estimates. The application does not provide calibrated
  prediction intervals.
- The API has no authentication and is not hardened for unrestricted public
  use. Do not expose it with sensitive or privileged data.

## API

FastAPI exposes interactive OpenAPI documentation at `/docs` and these
important endpoints:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Process liveness; does not establish model readiness |
| `GET` | `/ready` | Model readiness; returns 503 until model initialization succeeds |
| `GET` | `/model/info` | Candidate 03 metadata and ordered feature names |
| `GET` | `/data/status` | Dataset availability, coverage, and freshness |
| `GET` | `/stations` | Station metadata from the configured dataset |
| `GET` | `/stations/eligibility` | Eligibility for an origin date |
| `GET` | `/stations/{station_id}/observations` | Historical station summary and daily AQI |
| `GET` | `/forecasts/dates/{station_id}` | Reconstructable origin-date bounds |
| `POST` | `/forecasts` | Automatic saved-data forecast and persistence |
| `POST` | `/predictions` | Forecast from supplied historical observations |
| `GET` | `/predictions/manual/scenario/example` | Load source observations for a scenario |
| `POST` | `/predictions/manual/scenario` | Observation-based scenario estimate |
| `POST` | `/predictions/manual` | Advanced 41-feature model estimate |
| `GET` | `/forecast-history` | Persisted forecasts, filters, and metrics |
| `POST` | `/forecast-history/refresh-actuals` | Match valid target-day actual AQI |

`/health` is process health only; `/ready` checks model initialization, not
dataset freshness. Use `/data/status` to inspect data availability and age.
The dashboard calls the API from the Streamlit server, not directly from
browser JavaScript, so API CORS middleware is not required for this topology.
If browser-side API calls are added later, configure a restricted origin list
rather than a wildcard.

## Local installation and execution

Python **3.12.3** is the version recorded by the Candidate 03 manifest and
tested in this repository. From the project root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Before starting FastAPI, provide:

1. `models/candidate_03.json` and `models/candidate_03_manifest.json` (or
   configure their paths as described below).
2. The prepared hourly observations dataset.
3. All five required eligibility-policy environment variables from the
   configuration table below. Their values are intentionally operator-chosen;
   this project does not define deployment-wide freshness or coverage policy.

Then start the API and dashboard in separate terminals:

```bash
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

```bash
.venv/bin/streamlit run src/dashboard/app.py
```

The dashboard defaults to `http://127.0.0.1:8000` for local development.
Automatic forecasts and historical reconstructions use the prepared dataset
configured on the API, not a local dashboard copy.

## Configuration

| Setting | Required | Meaning |
| --- | --- | --- |
| `AQI_API_BASE_URL` | No | Dashboard API origin; defaults to local API. Environment variable takes precedence over Streamlit secret. |
| `AQI_API_CONNECT_TIMEOUT_SECONDS` | No | Dashboard connection timeout; default 3 seconds. |
| `AQI_API_READ_TIMEOUT_SECONDS` | No | Dashboard response timeout; default 30 seconds. |
| `AQI_OBSERVATIONS_PATH` | No | API hourly Parquet/CSV file or supported directory. Default: `data/processed/hourly_observations.parquet`. |
| `AQI_FORECAST_DB_PATH` | No | SQLite history path. Default: `data/forecast_history.sqlite3`. |
| `AQI_MODEL_PATH` | No | Candidate 03 JSON path. Default: `models/candidate_03.json`. |
| `AQI_MODEL_MANIFEST_PATH` | No | Candidate 03 manifest path. Default: `models/candidate_03_manifest.json`. |
| `AQI_MAX_LATEST_OBSERVATION_AGE_MINUTES` | **Yes for API** | Operator-defined maximum latest-observation age. |
| `AQI_MIN_CURRENT_DAY_HOURLY_OBSERVATIONS` | **Yes for API** | Operator-defined minimum current-day hourly coverage. |
| `AQI_REQUIRE_VALID_CURRENT_DAY_AQI` | **Yes for API** | Operator-defined current-day AQI requirement (`true` or `false`). |
| `AQI_MIN_HISTORICAL_CONTEXT_DAYS` | **Yes for API** | Operator-defined minimum historical context. |
| `AQI_MAX_CPCB_WARMUP_GAP_MINUTES` | **Yes for API** | Operator-defined maximum CPCB calculation warm-up gap. |

Relative model artifact paths are resolved from the project root. Candidate 03
loading verifies the manifest, feature order, estimator configuration, and
model checksum. Keep both model files together and do not alter them.

For Streamlit Community Cloud, set the API origin in the app's **Secrets**
settings (or in a local, ignored `.streamlit/secrets.toml`):

```toml
[aqi]
api_base_url = "<deployment-assigned HTTPS origin of the FastAPI service>"
```

The value is a placeholder, not a project deployment URL. Never commit
`.streamlit/secrets.toml`, access tokens, or provider credentials.

## Deployment

### FastAPI on Render

[`render.yaml`](./render.yaml) describes a separate Python web service, Python
3.12.3, the API-only dependency set, startup command, and `/ready` health
check. The blueprint uses a paid `1c-2g` service and a persistent disk because
Render's free service filesystem is ephemeral and cannot retain SQLite history
across restarts/redeploys. It configures the observation file, model files,
and SQLite file under `/var/data`; the required eligibility policy values are
entered by the operator and are not supplied by the blueprint.

**Provisioning blocker:** the model JSON, manifest, and prepared Parquet file
are excluded from Git and are not downloaded by the blueprint. Provision these
files to the configured disk through an approved private artifact-transfer
process before the service can become ready. No artifact URL, credentials, or
live-data source is configured here. `/ready` remains unavailable if the model
cannot load. A single Render persistent disk is mounted by one service
instance, so this SQLite setup is not horizontally scalable. Back up the disk
and forecast history; a multi-instance deployment would require a repository
backend that supports a shared database.

### Streamlit Community Cloud

Deploy `src/dashboard/app.py` as a separate Streamlit application and provide
`[aqi].api_base_url` in Community Cloud Secrets. Community Cloud deploys the
Streamlit frontend only; it does not deploy the FastAPI backend. Select a
Python 3.12 runtime and ensure the backend is deployed, ready, and reachable
over HTTPS first. Do not use a local `localhost` URL in the hosted dashboard.

Community Cloud's ephemeral filesystem is not a suitable store for durable
SQLite forecast history. Keep history on the API host's persistent storage as
configured above. No deployment has been performed as part of this repository
preparation.

## Testing and verification

From the project root:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
.venv/bin/python -m pip check
```

The test suite covers AQI calculation, feature construction, prediction
contracts, API routes, persistence, dashboard communication/configuration,
and evaluation utilities. The full local test run uses the externally stored
dataset and model artifacts; provision any required inputs before running
data- or artifact-dependent tests from a clean clone.

## Project structure

```text
.
├── data/                 # Local external/raw/processed data; ignored by Git
├── models/               # Candidate 03 artifacts; ignored by Git
├── notebooks/            # Exploratory notebook workspace
├── reports/              # Reviewed evaluation and methodology evidence
├── src/
│   ├── api/              # FastAPI app, routes, schemas, dependencies
│   ├── dashboard/        # Streamlit pages, client, presentation
│   ├── data/             # Source ingestion and observations provider
│   ├── evaluation/       # Temporal evaluation, error analysis, SHAP
│   ├── features/         # CPCB AQI and leakage-aware feature builders
│   ├── forecasting/      # SQLite forecast repository
│   ├── models/           # Frozen model definition and packaging/inference
│   └── serving/          # Prediction-service orchestration
├── tests/                # Pytest regression and methodology tests
├── requirements.txt      # Full local/test/dashboard environment
├── requirements-api.txt  # Lean FastAPI runtime dependencies
└── render.yaml           # Render FastAPI service blueprint
```

## Attribution

AQI calculation follows the CPCB National Air Quality Index references listed
in `reports/aqi_calculation_report.json`. Historical observation values retain
their source station and agency metadata. Confirm source-data licensing and
redistribution requirements independently before distributing the dataset.

**Author:** Bubacarr Bah — AI/ML Engineer
