# NYC Ride Demand Forecasting

Large-scale NYC ride demand forecasting using Apache Spark, Spark ML, MLflow, FastAPI, and Streamlit.

## Project Overview

This project uses NYC TLC High Volume For-Hire Vehicle (HVFHV) trip data to forecast ride demand by pickup location and time.

Apache Spark is used for batch ingestion, data cleaning, aggregation, feature engineering, and machine learning.

## Technology Stack

- Python 3.12
- PySpark 3.5.8
- Spark ML
- MLflow
- Docker and Docker Compose
- FastAPI
- Streamlit

## Current Progress

- [x] Created GitHub repository and added collaborators
- [x] Created the project folder structure
- [x] Set up Python 3.12 and PySpark 3.5.8
- [x] Added project dependencies
- [x] Added Dockerfile and Docker Compose configuration
- [x] Verified Spark locally and through Docker
- [x] Downloaded 23 official HVFHV Parquet files locally
- [x] Validated the Parquet files before processing
- [x] Created a multi-month Spark ingestion pipeline
- [x] Cleaned pickup timestamps and pickup location IDs
- [x] Aggregated rides by pickup hour and pickup location
- [x] Created a simple Spark ML Linear Regression model
- [x] Logged the experiment, metrics, parameters, and model artifact using MLflow
- [ ] Develop the FastAPI prediction service
- [ ] Create the Streamlit dashboard
- [ ] Add automated unit and integration tests

## Current Dataset

The current local dataset contains 23 valid monthly HVFHV Parquet files:

- January–March 2024
- January–December 2025
- January–September 2026

The files contain approximately 10.84 GB of compressed Parquet data and 49,430,640 valid raw trip records after filtering missing pickup timestamps and pickup locations.

Raw and processed data are stored locally and are not committed to GitHub.

## Model Results

The current multi-month baseline model is a Spark ML Linear Regression model.

The model uses:

- Hour of day
- Day of week
- Month
- Pickup location

The data is split chronologically using `2026-01-01` as the cutoff date. Data before the cutoff is used for training, and data from the cutoff onward is used for testing.

| Metric | Value |
|---|---:|
| Aggregated demand rows | 4,235,605 |
| Training rows | 2,576,954 |
| Testing rows | 1,658,651 |
| MAE | 54.8842 |
| RMSE | 102.7345 |

The trained model is saved locally at:

```text
data/processed/baseline_model_multimonth
```

MAE measures the average prediction error. RMSE gives more weight to larger prediction errors.

## Data Source

The project uses official NYC TLC Trip Record Data:

[NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

The main dataset is:

```text
fhvhv_tripdata_YYYY-MM.parquet
```

## Data Flow

```mermaid
flowchart LR
    A["NYC TLC HVFHV Parquet Files"] --> B["Spark Ingestion"]
    B --> C["Cleaning and Aggregation"]
    C --> D["Hourly Demand Dataset"]
    D --> E["Spark ML Model"]
    E --> F["MLflow Tracking"]
    F --> G["FastAPI and Streamlit"]
```

## Output Schema

The processed demand dataset contains:

```text
pickup_hour
pickup_location_id
trip_count
```

- `pickup_hour`: Hour of the ride pickup.
- `pickup_location_id`: NYC TLC pickup zone ID.
- `trip_count`: Number of rides for the specified hour and pickup location.

## Repository Structure

```text
nyc-ride-demand-forecasting/
├── docs/
│   └── Project documentation and design notes
├── scripts/
│   └── Utility and execution scripts
├── src/
│   ├── deployment/
│   │   └── FastAPI and Streamlit code
│   ├── ingestion/
│   │   ├── read_trips.py
│   │   └── read_trips2.py
│   ├── modeling/
│   │   └── train_baseline.py
│   └── processing/
│       └── aggregate_demand.py
├── tests/
│   └── test_spark.py
├── Dockerfile
├── docker-compose.yaml
├── requirements.txt
├── README.md
├── .dockerignore
└── .gitignore
```

## Local Generated Directories

The following directories and files are generated locally and ignored by Git:

```text
data/raw/
data/processed/
spark-warehouse/
checkpoints/
mlruns/
mlartifacts/
mlflow.db
```

## Running the Project

Validate the Docker Compose configuration:

```powershell
docker compose config
```

Start the MLflow server:

```powershell
docker compose up -d mlflow
```

Run the Spark tests:

```powershell
docker compose run --rm spark python tests/test_spark.py
```

Run the multi-month ingestion pipeline:

```powershell
docker compose run --rm spark python src/ingestion/read_trips2.py
```

Run the demand aggregation pipeline:

```powershell
docker compose run --rm spark python src/processing/aggregate_demand.py
```

Run the Spark ML training pipeline:

```powershell
docker compose run --rm spark python src/modeling/train_baseline.py
```

Open the MLflow interface:

[http://localhost:5001](http://localhost:5001)

## MLflow Experiment

The current experiment is:

```text
NYC Ride Demand Baseline
```

The experiment tracks:

- Training and testing row counts
- Model type
- Model features
- Training cutoff date
- Regularization value
- MAE
- RMSE
- Spark ML model artifact

## Planned Work

- [ ] Develop the FastAPI prediction service
- [ ] Create the Streamlit dashboard
- [ ] Add automated Parquet data-quality checks
- [ ] Add unit and integration tests
- [ ] Add taxi-zone lookup information
- [ ] Improve feature engineering
- [ ] Add lag and rolling-window demand features
- [ ] Compare additional simple Spark ML models
- [ ] Add additional MLflow experiments
- [ ] Register and compare candidate models
- [ ] Document final results, limitations, and future work
- [ ] Prepare the final presentation and live demonstration

## Proposed Team Responsibilities

### Data Ingestion and Processing

- Generalize ingestion for multiple HVFHV Parquet files.
- Clean and validate the raw trip records.
- Aggregate trips by pickup hour and pickup location.
- Maintain the processed-data schema.
- Document the dataset and processing workflow.

### Spark ML and MLflow

- Create time-based and location-based features.
- Train and evaluate Spark ML models.
- Compare model performance using MAE and RMSE.
- Track experiments and model artifacts with MLflow.
- Document model assumptions and limitations.

### Application and Testing

- Develop the FastAPI prediction service.
- Create the Streamlit dashboard.
- Connect the trained model to the application.
- Add unit and integration tests.
- Maintain project documentation.

## Collaboration Guidelines

- Do not commit raw or processed data files.
- Pull the latest changes before starting new work.
- Use branches for new features and fixes.
- Open pull requests before merging changes into `main`.
- Coordinate before editing the same file.
- Keep commits focused and descriptive.
- Use clear commit messages.
- Review pull requests when possible.
- Preserve the shared processed-data schema when modifying the pipeline.