# NYC Ride Demand Forecasting

Large-scale NYC ride demand forecasting using Apache Spark, Spark ML, MLflow, FastAPI, and Streamlit.

## Project Overview

This project uses NYC TLC High Volume For-Hire Vehicle (HVFHV) trip data to forecast ride demand by pickup location and time.

Apache Spark is used for batch ingestion, data processing, feature engineering, and machine learning. Kafka is not currently part of the project scope.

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
- [x] Downloaded the official January 2025 HVFHV Parquet dataset locally
- [x] Created the initial Spark ingestion pipeline
- [x] Aggregated rides by pickup hour and pickup location
- [x] Created a Spark ML baseline regression model
- [x] Logged the baseline experiment using MLflow

## Baseline Model Results

The preliminary baseline model was trained using January 2025 data.

- Training rows: 144,808
- Testing rows: 42,212
- MAE: 67.4912
- RMSE: 94.6911

These results are preliminary and will be updated after training on multiple months of data.

## Data Source

The project uses official NYC TLC Trip Record Data:

https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

The main dataset is:

```text
fhvhv_tripdata_YYYY-MM.parquet
```

Raw and processed data are stored locally and are not committed to GitHub.

## Data Flow

```mermaid
flowchart LR
    A[NYC TLC HVFHV Parquet Files] --> B[Spark Ingestion]
    B --> C[Cleaning and Aggregation]
    C --> D[Hourly Demand Dataset]
    D --> E[Spark ML Model]
    E --> F[MLflow Tracking]
    F --> G[FastAPI and Streamlit]
```

## Output Schema

The processed demand dataset currently contains:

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
│   │   └── FastAPI and Streamlit deployment code
│   ├── ingestion/
│   │   └── read_trips.py
│   ├── modeling/
│   │   └── train_baseline.py
│   └── processing/
│       └── Data cleaning and feature processing code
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

Run the Spark ingestion pipeline:

```powershell
docker compose run --rm spark python src/ingestion/read_trips.py
```

Run the baseline Spark ML model:

```powershell
docker compose run --rm spark python src/modeling/train_baseline.py
```

Open the MLflow interface:

```text
http://localhost:5001
```

## MLflow Experiment

The current experiment is:

```text
NYC Ride Demand Baseline
```

The baseline run tracks:

- Training and testing row counts
- Model type
- Number of trees
- Maximum tree depth
- MAE
- RMSE
- Spark ML model artifact

## Planned Work

- [ ] Expand ingestion to multiple HVFHV months
- [ ] Process approximately 15–20 GB of project data
- [ ] Add data-quality checks
- [ ] Add taxi-zone lookup information
- [ ] Separate ingestion and processing into independent modules
- [ ] Improve feature engineering
- [ ] Add lag and rolling-window demand features
- [ ] Compare multiple Spark ML models
- [ ] Add additional MLflow experiments
- [ ] Register and compare candidate models
- [ ] Develop the FastAPI prediction service
- [ ] Create the Streamlit dashboard
- [ ] Add unit and integration tests
- [ ] Document final results and limitations

## Proposed Team Responsibilities

### Data Ingestion and Processing

- Generalize ingestion for multiple HVFHV Parquet files.
- Add data-quality checks.
- Process and partition the data.
- Add taxi-zone lookup information.
- Maintain the processed-data schema.

### Spark ML and MLflow

- Create time-based and location-based features.
- Train and evaluate Spark ML models.
- Compare model performance using MAE and RMSE.
- Track experiments and model artifacts with MLflow.

### Application and Testing

- Develop the Streamlit dashboard.
- Connect the trained model to FastAPI.
- Add unit and integration tests.
- Maintain project documentation.

## Collaboration Guidelines

- Do not commit raw or processed data files.
- Pull the latest changes before pushing.
- Coordinate before editing the same file.
- Keep commits focused and descriptive.
- Use clear commit messages.
- Preserve the shared processed-data schema when modifying the pipeline.