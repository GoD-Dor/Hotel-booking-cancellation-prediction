# Hotel Booking Cancellation Prediction — MLOps Project

## Project Overview

This project focuses on building an MLOps pipeline for predicting hotel booking cancellations using the Hotel Booking Demand dataset.

The objective is to prepare reliable, reproducible, and model-ready data that can be used by machine learning components developed as part of the team project.

## Dataset

**Hotel Booking Demand**

- Source: [Kaggle — Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- Original authors: Nuno Antonio, Ana Almeida, and Luis Nunes
- Original dataset: 119,390 rows and 32 columns
- License: CC BY 4.0

Download `hotel_bookings.csv` and place it in:

```text
data/raw/hotel_bookings.csv
```

The raw dataset and generated data files are excluded from Git.

## Data Pipeline — Person 1

The data preparation pipeline consists of six main stages.

### 1. Data Ingestion

- Load the raw CSV dataset.
- Verify its SHA-256 checksum using a source manifest.
- Check the expected dataset schema.
- Record dataset provenance.

### 2. Data Validation

- Check required columns and missing values.
- Detect duplicate records.
- Validate binary and categorical values.
- Check numerical constraints and date formats.
- Generate a validation report.

Output: `reports/data_validation.json`

### 3. Data Cleaning

- Remove exact duplicate rows.
- Replace missing `children` values with zero.
- Replace negative ADR values with missing values.
- Preserve missing values in `country`, `agent`, and `company` for subsequent preprocessing.

Output: `data/processed/hotel_bookings_cleaned.csv`

### 4. Feature Engineering

Create additional features, including:

- `total_guests`
- `total_nights`
- `arrival_date`
- `has_weekend_stay`
- `has_weekday_stay`
- `lead_time_category`
- `is_family`

Output: `data/processed/hotel_bookings_features.csv`

### 5. Data Splitting

The dataset is split chronologically according to the booking date,
calculated as:

`booking_date = arrival_date - lead_time`

The split boundaries are:

| Dataset | Booking date range | Rows |
|---|---|---:|
| Training | 2013-06-24 to 2016-12-02 | 54,730 |
| Validation | 2016-12-03 to 2017-02-20 | 13,078 |
| Test | 2017-02-21 to 2017-08-31 | 13,154 |

Training rows are retained only when their outcome was known
by the validation cutoff (`reservation_status_date <= 2016-12-03`).

A total of 6,434 unresolved training rows are excluded.

The split manifest records the dataset SHA-256 checksum, cutoff dates,
split sizes, date ranges, and target distributions.

**Dataset SHA-256 checksum:**

`eafcf97ada4cfc8201731c52181ceecb6f553db4f0f6503f06c3601e33a760fd`
### 6. Data Preprocessing

- Separate numerical and categorical features.
- Handle missing values.
- Scale numerical features.
- Encode categorical features using One-Hot Encoding.
- Fit the preprocessing pipeline on the training set only.
- Apply the fitted transformations to validation and test sets.

The resulting datasets contain **232 transformed features**.
The fitted preprocessing pipeline is saved as:

```text
models/preprocessor.joblib
```

Processed matrices are stored in:

```text
data/processed/model_ready/
```

## Project Structure

```text
hotel-booking-mlops/
│
├── configs/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── models/
│
├── reports/
│   ├── data_cleaning.json
│   └── data_validation.json
│
├── src/
│   └── hotel_booking_mlops/
│       ├── data/
│       │   ├── ingest.py
│       │   ├── validate.py
│       │   ├── clean.py
│       │   └── split.py
│       │
│       └── models/     # training, evaluation, registry
│       └── features/
│           ├── build_features.py
│           └── preprocess.py
│
├── tests/
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)

### 1. Clone the repository

```bash
git clone https://github.com/GoD-Dor/Hotel-booking-cancellation-prediction.git
cd Hotel-booking-cancellation-prediction
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Prepare the dataset

Download the dataset from Kaggle and place `hotel_bookings.csv` inside `data/raw/`.

### 4. Run the pipeline

Execute the following commands in order:

```bash
# First run: add --record-source, then check the SHA-256 starts with 7c2ae42a
uv run python -m hotel_booking_mlops.data.ingest --record-source
uv run python -m hotel_booking_mlops.data.validate
uv run python -m hotel_booking_mlops.data.clean
uv run python -m hotel_booking_mlops.features.build_features
uv run python -m hotel_booking_mlops.data.split
uv run python -m hotel_booking_mlops.features.preprocess
```

**Note:** Use `--record-source` when initializing the source manifest for a newly downloaded dataset. For subsequent runs with the same dataset, use the ingestion command without this option to verify its checksum against the existing manifest.

## Code Quality

Ruff is used for Python linting.

Run:

```bash
uv run ruff check src
```

Run the automated test suite:

```bash
uv run pytest
```

The tests cover the data pipeline, the model and the reloaded registered model.

## Current Results

| Metric | Result |
|---|---:|
| Original dataset | 119,390 rows |
| Cleaned dataset | 87,396 rows |
| Features after engineering | 39 columns |
| Numerical features before encoding | 18 |
| Categorical features before encoding | 10 |
| Final transformed features | 232 |

## Model training and MLflow (Person 2)

### Run
After the data pipeline (on a fresh clone, run ingestion once with --record-source):

    uv run python -m hotel_booking_mlops.models.train
    uv run python -m hotel_booking_mlops.models.evaluate
    uv run python -m hotel_booking_mlops.models.final_test
    uv run python -m hotel_booking_mlops.models.register
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

final_test refuses to run while reports/test_metrics.json exists. Remove that
file only to rebuild the same model, never to choose a new one.

### Models compared

| Model (validation) | Average precision | Best F1 |
|---|---|---|
| Random Forest | 0.599 | 0.608 |
| Gradient Boosting | 0.598 | 0.616 |
| Logistic Regression | 0.585 | 0.595 |
| Decision Tree | 0.539 | not tuned |
| Dummy | 0.291 | not tuned |

### Model
Gradient Boosting, version 1, threshold 0.278 chosen on validation (F1).
Random Forest had almost the same average precision but a lower F1.

| Test | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|
| All | 0.475 | 0.804 | 0.597 | 0.563 |
| City Hotel | 0.439 | 0.824 | 0.573 | 0.534 |
| Resort Hotel | 0.576 | 0.765 | 0.658 | 0.632 |

### Limits
- About half of the flagged bookings are not canceled.
- arrival_date_year was removed: with the label filter, every 2017 booking
  left in training was canceled.
- The label filter may still bias other inputs.
- Probability calibration was not checked.

### For Person 3 (API)
- Get the release/model folder from Person 2 (it is not in Git).
- Load it with mlflow.sklearn.load_model("release/model").
- Send the fields listed in input_fields of release_manifest.json.
- Probability: predict_proba(data)[:, 1]. Canceled if probability >= threshold.
- Check your result against the fixture in release_manifest.json.


## Team Contributions

This project is developed collaboratively.

**Person 1 — Data Engineering and Preprocessing**

Responsible for:
- Data ingestion and integrity checks
- Data validation
- Data cleaning
- Feature engineering
- Dataset splitting
- Data preprocessing and encoding

**Person 2 - Model Training and MLflow**

Model comparison, experiment tracking, threshold selection, final test,
model registry, release manifest and model tests.

Other project components are handled by the remaining team members.

## License and Data Attribution

The Hotel Booking Demand dataset is distributed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.

Dataset source: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

## Inference API, Docker & Kubernetes Deployment (Person 3)

### 1. Local API Execution
Ensure release/model/ and release_manifest.json are present in the project root, then start the FastAPI server:
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000

Available endpoints:
- GET /health: Liveness check
- GET /ready: Readiness check verifying MLflow model and manifest are loaded (returns 503 if unavailable)
- POST /predict: Validates 22 booking fields (rejecting extra/leakage fields) and returns probability, predicted class, threshold, and model version
- GET /metrics: Prometheus-compatible request, latency, and prediction metrics

Run end-to-end smoke test:
uv run python scripts/smoke_test_api.py http://localhost:8000

### 2. Docker & Docker Compose
Build and run the containerized service (non-root user):
docker compose up -d --build

### 3. Kubernetes Deployment
Apply Deployment (with probes and resource limits) and NodePort Service:
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl rollout status deployment/hotel-cancellation-api
