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

- Load the original Hotel Booking Demand CSV dataset.
- Verify its SHA-256 checksum against an independently defined expected checksum.
- Validate the expected source schema (32 columns).
- Record dataset provenance in `data/raw/source_manifest.json`.
- Verify source integrity on every ingestion, including when initializing the local manifest.
- Reject modified or unexpected source files.

**Expected source SHA-256:**

```text
7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06
```

The local source manifest is used for provenance tracking. Checksum verification does not depend on the presence of this manifest.

### 2. Data Validation

- Check required columns and missing values.
- Validate numeric data types and numerical constraints.
- Validate binary and categorical values.
- Check reservation status date formats.
- Detect and report duplicate records without automatically removing them.
- Record row-level validation issues with the affected column, value, row index, and reason.
- Generate a JSON validation report containing errors, warnings, and detailed checks.

Validation failures stop the validation command and prevent invalid data from silently proceeding through the pipeline.

**Output:** `reports/data_validation.json`

### 3. Data Cleaning

- Preserve exact duplicate observations and flag them using `possible_duplicate`.
- Record duplicate groups, affected rows, extra occurrences, and the number of removed rows (zero).
- Replace missing `children` values with zero.
- Replace negative ADR values with missing values (`NaN`).
- Preserve missing values in `country`, `agent`, and `company` for subsequent preprocessing.
- Generate a JSON cleaning report documenting the applied operations.

**Output:** `data/processed/hotel_bookings_cleaned.csv`

**Cleaning report:** `reports/data_cleaning.json`

**Important:** Exact duplicate rows are preserved because the source dataset does not provide a booking identifier that would establish whether identical records represent the same booking.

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

### Feature Mapping and Data Lineage

The source dataset contains 32 original columns. The feature engineering stage adds seven derived columns, while the splitting stage selects 28 approved model features.

#### Original source columns

| Category | Original columns |
|---|---|
| Booking and target | `hotel`, `is_canceled` |
| Arrival information | `arrival_date_year`, `arrival_date_month`, `arrival_date_week_number`, `arrival_date_day_of_month` |
| Stay duration | `stays_in_weekend_nights`, `stays_in_week_nights` |
| Guests | `adults`, `children`, `babies` |
| Booking preferences | `meal`, `reserved_room_type`, `assigned_room_type` |
| Customer origin and channels | `country`, `market_segment`, `distribution_channel` |
| Customer history | `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled` |
| Booking and payment | `booking_changes`, `deposit_type`, `agent`, `company` |
| Other booking information | `days_in_waiting_list`, `adr`, `required_car_parking_spaces`, `total_of_special_requests` |
| Reservation outcome | `reservation_status`, `reservation_status_date` |

#### Derived columns

| Derived column | Calculation |
|---|---|
| `total_guests` | Adults + children + babies |
| `total_nights` | Weekend nights + weekday nights |
| `arrival_date` | Constructed from arrival year, month and day |
| `has_weekend_stay` | 1 if weekend nights > 0 |
| `has_weekday_stay` | 1 if weekday nights > 0 |
| `lead_time_category` | Categorization of `lead_time` |
| `is_family` | 1 if children + babies > 0 |

#### Feature selection

The splitting stage selects 28 columns:

- 22 original source features.
- 6 derived features.
- The target `is_canceled` is stored separately and is never used as an input feature.

The following original columns are not included in the 28 selected features:

`is_canceled` (target), `assigned_room_type`, `booking_changes`, `agent`, `company`, `days_in_waiting_list`, `adr`, `total_of_special_requests`, `reservation_status`, and `reservation_status_date`.

`arrival_date` is also excluded from the selected model features. It is used to calculate `booking_date` for chronological splitting.

**Important:** `arrival_date_year` is selected in the 28-column split but removed later by `add_features()` before model preprocessing. Therefore, the model receives 27 input columns before preprocessing.

`reservation_status_date` is used to enforce training-label availability at the validation cutoff. It is not passed to the estimator.

#### Data lineage summary

| Stage | Columns |
|---|---:|
| Original source dataset | 32 |
| After data cleaning (`possible_duplicate` added) | 33 |
| After feature engineering | 40 |
| Selected split inputs | 28 |
| Inputs after `arrival_date_year` removal | 27 |
| Target | 1, stored separately |

**Data quality flag:** `possible_duplicate` is preserved in the cleaned and
feature-engineered datasets for traceability. It is not included in the
28 approved model input features.

### 5. Data Splitting

The dataset is split chronologically according to the booking date, calculated as:

```text
booking_date = arrival_date - lead_time
```

The split process uses chronological boundaries to separate training, validation, and test observations.

Training rows are retained only when their outcome was known by the validation cutoff:

```text
reservation_status_date <= validation_start
```

The split manifest records:

- Input dataset SHA-256 checksum
- Split method and cutoff dates
- Number of rows in each split
- Date ranges
- Target distributions
- Number of unresolved training observations excluded

**Reproducibility note:** The previously generated split statistics and manifest were produced under the earlier duplicate-removal policy. They must not be considered the final split results after changing the cleaning policy to preserve duplicate observations. The split must be regenerated and reviewed in coordination with Person 2 before using updated results for model training or evaluation.

### 6. Data Preprocessing

- Separate numerical and categorical features.
- Handle missing values.
- Scale numerical features.
- Encode categorical features using One-Hot Encoding.
- Fit the preprocessing pipeline on the training set only.
- Apply the fitted transformations to validation and test sets.

The fitted preprocessing pipeline is saved as:

```text
models/preprocessor.joblib
```

Processed matrices are stored in:

```text
data/processed/model_ready/
```

The number of transformed features and preprocessing artifacts must be checked again after the final dataset split is agreed upon.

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

### 4. Run the data preparation stages

Execute the ingestion, validation, and cleaning commands:

```bash
# Verify source integrity and initialize/update the local provenance manifest
uv run python -m hotel_booking_mlops.data.ingest --record-source

# Validate the original dataset
uv run python -m hotel_booking_mlops.data.validate

# Clean and report the dataset
uv run python -m hotel_booking_mlops.data.clean
```

The following stages are part of the complete data pipeline:

```bash
uv run python -m hotel_booking_mlops.features.build_features
uv run python -m hotel_booking_mlops.data.split
uv run python -m hotel_booking_mlops.features.preprocess
```

**Note:** The expected SHA-256 checksum is defined independently in the ingestion code. The `--record-source` option records local provenance; it does not bypass checksum verification. Subsequent ingestion runs can omit this option.

**Coordination note:** Before regenerating splits and preprocessing artifacts after a change to the cleaning policy, coordinate with Person 2 to agree on the dataset version and evaluation boundaries.

## Code Quality

Ruff is used for Python linting.

Run:

```bash
uv run ruff check src tests
```

Check formatting:

```bash
uv run ruff format --check src tests
```

Run the automated test suite:

```bash
uv run pytest
```

The tests cover data ingestion, validation, cleaning, splitting, preprocessing, the model, and the reloaded registered model.

## Current Data Preparation Status — Person 1

| Item | Status |
|---|---|
| Original dataset | 119,390 rows |
| Original source columns | 32 |
| Source checksum verification | Implemented |
| Source schema verification | Implemented |
| Local provenance manifest | Implemented |
| Exact duplicate handling | Preserved and flagged |
| Missing `children` values | Replaced with zero |
| Negative ADR values | Replaced with missing values |
| Row-level validation issues | Implemented |
| Automated validation tests | Implemented |

**Important:** Previous cleaned row counts, split statistics, and preprocessing artifacts correspond to the earlier duplicate-removal policy. They should not be reported as final results for the updated pipeline until the complete data pipeline has been regenerated and reviewed.

## Model training and MLflow (Person 2)

### Run

After the data pipeline (on a fresh clone, run ingestion once with `--record-source`):

```bash
uv run python -m hotel_booking_mlops.models.train
uv run python -m hotel_booking_mlops.models.evaluate
uv run python -m hotel_booking_mlops.models.final_test
uv run python -m hotel_booking_mlops.models.register
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`final_test` refuses to run while `reports/test_metrics.json` exists. Preserve the existing report as the historical test result. Do not delete it to overwrite or replace the original evaluation.

### Models compared — historical validation results

| Model (validation) | Average precision | Best F1 |
|---|---:|---:|
| Random Forest | 0.599 | 0.608 |
| Gradient Boosting | 0.598 | 0.616 |
| Logistic Regression | 0.585 | 0.595 |
| Decision Tree | 0.539 | not tuned |
| Dummy | 0.291 | not tuned |

### Model — historical test results

Gradient Boosting, version 1, with threshold 0.278 selected on the complete validation set using F1. Random Forest had almost the same average precision but a lower F1.

| Test | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| All | 0.475 | 0.804 | 0.597 | 0.563 |
| City Hotel | 0.439 | 0.824 | 0.573 | 0.534 |
| Resort Hotel | 0.576 | 0.765 | 0.658 | 0.632 |

### Evaluation limitations — audit findings

- The validation set contains 13,078 observations. Only 6,237 (47.69%) had a `reservation_status_date` on or before the test boundary (2017-02-21).
- The remaining 6,841 observations (52.31%) had outcome dates after the test boundary. Their labels were therefore not mature at the simulated evaluation date.
- Model comparison in `train.py` and threshold selection in `evaluate.py` and `final_test.py` use the complete validation set, including these immature labels.
- Consequently, model selection and the threshold of 0.278 may be affected by retrospective label information. The historical test metrics must not be interpreted as a strictly time-forward evaluation.
- The existing test report is preserved as a historical result. A new evaluation using only mature validation labels should be performed separately, in coordination with Person 2. Its results must be reported separately from the original test metrics.
- `arrival_date_year` was removed from the estimator inputs because, under the existing training selection rule, every 2017 arrival retained in training was canceled.
- The training label filter may still introduce selection bias in other features.
- Probability calibration was not checked.

### For Person 3 (API)

- Get the release/model folder from Person 2 (it is not in Git).
- Load it with `mlflow.sklearn.load_model("release/model")`.
- Send the fields listed in input_fields of release_manifest.json.
- Probability: `predict_proba(data)[:, 1]`. Canceled if probability >= threshold.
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
- Data provenance and reproducibility

**Person 2 — Model Training and MLflow**

Model comparison, experiment tracking, threshold selection, final test, model registry, release manifest and model tests.

Other project components are handled by the remaining team members.

## License and Data Attribution

The Hotel Booking Demand dataset is distributed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.

Dataset source: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

## Inference API, Docker & Kubernetes Deployment (Person 3)

### 1. Local API Execution

Ensure release/model/ and release_manifest.json are present in the project root, then start the FastAPI server:

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Available endpoints:

- GET /health: Liveness check
- GET /ready: Readiness check verifying MLflow model and manifest are loaded (returns 503 if unavailable)
- POST /predict: Validates 22 booking fields (rejecting extra/leakage fields) and returns probability, predicted class, threshold, and model version
- GET /metrics: Prometheus-compatible request, latency, and prediction metrics

Run end-to-end smoke test:

```bash
uv run python scripts/smoke_test_api.py http://localhost:8000
```

### 2. Docker & Docker Compose

Build and run the containerized service (non-root user):

```bash
docker compose up -d --build
```

### 3. Kubernetes Deployment

Apply Deployment (with probes and resource limits) and NodePort Service:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl rollout status deployment/hotel-cancellation-api
```