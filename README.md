
# NYC Ride Demand Forecasting

DATA 226 | Big Data and Data Warehouse | Group Project

Large-scale NYC ride demand forecasting using Apache Spark, Spark ML, MLflow, FastAPI, Streamlit, and Docker.

## Project Overview

This project uses NYC Taxi and Limousine Commission (TLC) High Volume For-Hire Vehicle (HVFHV) trip records to forecast hourly ride demand by pickup location.

Apache Spark is used for large-scale data ingestion, cleaning, aggregation, feature engineering, and machine learning. MLflow is used for experiment tracking, while FastAPI and Streamlit provide model serving and an interactive user interface.

The objective is to demonstrate an end-to-end big data and machine learning pipeline that can support transportation planning, driver allocation, and resource management.

## Technology Stack

- Python 3.12
- Java 17
- PySpark 3.5.8
- Apache Spark
- Spark ML
- MLflow
- FastAPI
- Uvicorn
- Streamlit
- Pandas
- Docker and Docker Compose
- Git and GitHub

## Dataset

The project uses official NYC TLC High Volume For-Hire Vehicle (HVFHV) trip data.

Data source: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

The dataset contains 24 selected monthly Parquet files:

| Year | Months | Number of Files |
|---|---|---:|
| 2024 | January–March | 3 |
| 2025 | January–December | 12 |
| 2026 | January–September | 9 |
| **Total** | | **24** |

The selected files represent 24 months of data but do not form a continuous 24-month period.

The monthly files follow the naming convention:

```text
fhvhv_tripdata_YYYY-MM.parquet
```

### Dataset Statistics

| Statistic | Value |
|---|---:|
| Monthly Parquet files | 24 |
| Total raw dataset size (bytes) | 12,017,764,277 |
| Total raw dataset size (GB) | 12.02 GB |
| Total raw dataset size (GiB) | 11.19 GiB |
| Valid raw trip records | 494,301,640 |
| Aggregated demand records | 4,235,605 |
| Aggregated dataset size | 11.50 MB |
| Reduction in record count | 99.14% |
| Reduction in storage size | Approximately 99.90% |

The raw trip records are reduced to hourly demand records grouped by pickup location. This significantly reduces the amount of data required for machine learning.

The storage reduction results from column selection, aggregation, and Parquet storage efficiency. Individual trip-level details are not retained in the aggregated dataset.

Raw data, processed datasets, and trained models are stored locally and are not committed to GitHub.

### Taxi Zone Lookup

The project also uses the official NYC TLC taxi zone lookup table to map pickup location IDs to borough and zone names.

[NYC TLC Taxi Zone Lookup CSV](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)

The reference file is included in the repository at:

```text
data/reference/taxi_zone_lookup.csv
```

## System Architecture

```mermaid
flowchart TD
    A["NYC TLC HVFHV Parquet Files"] --> B["Apache Spark Ingestion"]
    B --> C["Data Cleaning"]
    C --> D["Hourly Demand Aggregation"]
    D --> E["Processed Parquet Dataset"]
    E --> F["Feature Engineering"]
    F --> G["Spark ML Linear Regression"]
    G --> H["Model Evaluation"]
    G --> I["Saved Spark ML Pipeline"]
    H --> J["MLflow Experiment Tracking"]
    G --> J
    I --> K["FastAPI Prediction Service"]
    L["Streamlit Dashboard"] -->|Prediction Request| K
    K -->|Predicted Trip Count| L
    M["Taxi Zone Lookup CSV"] --> L
```

Docker Compose provides the execution environment for Spark, MLflow, FastAPI, and Streamlit.

Spark processing, model training, and inference are performed using local-mode Spark inside Docker containers.

## Data Ingestion and Cleaning

The multi-month ingestion pipeline reads all selected monthly HVFHV Parquet files using Apache Spark.

The main processing steps are:

1. Read monthly Parquet files from the raw data directory.
2. Select pickup timestamps and pickup location IDs.
3. Convert pickup timestamps to the timestamp data type.
4. Convert pickup location IDs to the integer data type.
5. Remove records with missing pickup timestamps or pickup location IDs.
6. Prepare the cleaned records for hourly demand aggregation.

The pipeline processes 494,301,640 valid trip records after null filtering.

## Demand Aggregation

Trip records are aggregated by pickup hour and pickup location ID.

Spark truncates each pickup timestamp to the corresponding hour, groups the records by pickup hour and location, and calculates the total number of trips.

Two aggregation approaches are implemented.

### Original Aggregation

Script:

```text
src/processing/aggregate_demand.py
```

- Reads all selected monthly Parquet files together.
- Cleans the trip records.
- Groups trips by pickup hour and pickup location ID.
- Calculates hourly trip counts.
- Saves the aggregated demand dataset.

Output:

```text
data/processed/demand/
```

### Alternative Batched Aggregation

Script:

```text
src/processing/aggregate_demand_batched.py
```

- Processes one monthly Parquet file at a time.
- Cleans and aggregates each monthly file independently.
- Stores intermediate monthly aggregation results.
- Performs a final global aggregation to combine overlapping hourly demand records.
- Provides an alternative approach for environments with limited computational resources.

Intermediate output:

```text
data/processed/demand_batched_temp/
```

Final output:

```text
data/processed/demand_batched/
```

The batched aggregation pipeline writes to a separate directory without overwriting the original demand dataset.

### Aggregation Verification

Both aggregation approaches were compared using Apache Spark.

| Verification Metric | Original Aggregation | Batched Aggregation |
|---|---:|---:|
| Total valid trips | 494,301,640 | 494,301,640 |
| Aggregated demand records | 4,235,605 | 4,235,605 |

Additional verification was performed using Spark `exceptAll()` in both directions.

| Comparison | Differences |
|---|---:|
| Original minus batched | 0 |
| Batched minus original | 0 |

The results confirm that both aggregation approaches produce identical hourly demand records and trip counts for the selected dataset.

## Output Schema

The processed demand dataset contains the following columns:

| Column | Data Type | Description |
|---|---|---|
| `pickup_hour` | Timestamp | Hour of the ride pickup |
| `pickup_location_id` | Integer | NYC TLC pickup zone ID |
| `trip_count` | Long | Number of rides during the specified hour and location |

## Feature Engineering

The following features are extracted from the aggregated demand dataset:

| Feature | Description |
|---|---|
| `hour_of_day` | Hour of pickup |
| `day_of_week` | Day of the week |
| `month` | Month of pickup |
| `pickup_location` | Categorical pickup location |

The target variable is `trip_count`.

Spark ML preprocessing components include:

- `StringIndexer`
- `OneHotEncoder`
- `VectorAssembler`

The pickup location is converted into a categorical feature representation before being combined with the time-based features.

## Machine Learning Model

The project uses a Spark ML Linear Regression model as the baseline forecasting model.

The Spark ML pipeline consists of:

```mermaid
flowchart LR
    A["Input Features"] --> B["StringIndexer"]
    B --> C["OneHotEncoder"]
    C --> D["VectorAssembler"]
    D --> E["Linear Regression"]
    E --> F["Predicted Trip Count"]
```

### Model Configuration

| Parameter | Value |
|---|---|
| Model | Linear Regression |
| Framework | Spark ML |
| Maximum iterations | 20 |
| Regularization parameter | 0.1 |
| Elastic net parameter | 0.0 |
| Training cutoff | January 1, 2026 |
| Timezone | America/New_York |

Negative predicted trip counts are replaced with zero during evaluation and prediction because ride demand cannot be negative.

### Training and Testing Split

The dataset is split chronologically using `2026-01-01` as the cutoff date.

- Training data: Records before January 1, 2026.
- Testing data: Records from January 1, 2026 onward.

A chronological split is used instead of a random split to preserve the time-based structure of the forecasting problem.

### Timezone Consistency

During deployment testing, a timezone inconsistency was identified between the original model training environment and the prediction service.

The ingestion, aggregation, training, FastAPI, and Streamlit components were configured to consistently use the `America/New_York` timezone.

The model was retrained and the application was tested again to ensure consistent predictions between FastAPI and Streamlit for the tested scenarios.

## Model Results

| Metric | Previous Model | Final Model |
|---|---:|---:|
| Aggregated demand records | 4,235,605 | 4,235,605 |
| Training records | 2,576,954 | 2,578,226 |
| Testing records | 1,658,651 | 1,657,379 |
| MAE | 54.8842 | 52.5816 |
| RMSE | 102.7345 | 97.7055 |

The final training run recorded:

- Approximately 4.20% lower MAE.
- Approximately 4.90% lower RMSE.

The timezone correction also changed which records fell before and after the chronological cutoff. Therefore, the two runs are not a controlled comparison using identical testing datasets.

### Evaluation Metrics

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted trip counts.
- **Root Mean Squared Error (RMSE):** Measures prediction error while assigning greater weight to larger errors.

Lower MAE and RMSE values indicate lower prediction errors.

The final trained Spark ML pipeline is saved locally at:

```text
data/processed/baseline_model_multimonth/
```

## MLflow Experiment Tracking

MLflow is used to record model configurations, evaluation metrics, and trained model artifacts.

Experiment name:

```text
NYC Ride Demand Baseline
```

Final MLflow run ID:

```text
09035d92f6de40349ec8c838c6ee9724
```

The experiment tracks:

- Model type
- Input features
- Training and testing record counts
- Training cutoff date
- Maximum iterations
- Regularization parameter
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Trained Spark ML model artifact

The final run ID refers to the team's local MLflow instance.

MLflow provides experiment history and allows comparison between different model training runs.

## FastAPI Prediction Service

FastAPI provides a REST API for serving predictions from the trained Spark ML pipeline.

The service loads the saved model and generates the required features from the pickup timestamp and location ID.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks service availability |
| POST | `/predict` | Generates a ride demand prediction |
| GET | `/docs` | Provides interactive Swagger documentation |

### Example Prediction Request

```json
{
  "pickup_hour": "2026-01-01T08:00:00",
  "pickup_location_id": 161
}
```

### Example Prediction Response

```json
{
  "pickup_hour": "2026-01-01T08:00:00-05:00",
  "pickup_location_id": 161,
  "predicted_trip_count": 310.1703
}
```

The prediction value is rounded here for documentation.

The API includes:

- Input validation.
- Pickup location ID range validation.
- New York timezone normalization.
- Error handling.
- Nonnegative prediction handling.
- Spark ML pipeline integration.

The location ID range check does not guarantee that every accepted location ID was observed during model training.

## Streamlit Dashboard

The Streamlit dashboard provides an interactive interface for generating hourly ride demand forecasts.

Users can select:

- NYC borough
- Pickup location or taxi zone
- Pickup date
- Pickup hour

The dashboard includes:

- Borough-based location filtering.
- Searchable taxi zone names.
- Official NYC TLC pickup location IDs.
- New York local time information.
- Predicted hourly ride demand.
- Dataset statistics.
- Model performance metrics.
- Model training details.
- System workflow explanation.

Streamlit communicates with FastAPI through the Docker Compose network.

The location selection focuses on the five NYC boroughs. Dataset statistics and model performance metrics displayed in the dashboard correspond to the verified final training run.

### Sample Dashboard Predictions

The following predictions were generated for January 1, 2026, at 8:00 AM EST.

| Borough | Pickup Location | Predicted Rides |
|---|---|---:|
| Manhattan | Midtown Center | 310 |
| Queens | JFK Airport | 454 |
| Brooklyn | Downtown Brooklyn/MetroTech | 118 |

These values represent rounded model predictions, not observed trip counts.

## Docker Integration

Docker and Docker Compose provide a consistent execution environment for the project.

| Service | Purpose | Port |
|---|---|---:|
| Spark | Data processing and model training | - |
| MLflow | Experiment tracking | 5001 |
| FastAPI | Model prediction service | 8000 |
| Streamlit | Interactive dashboard | 8501 |

The FastAPI container initializes its own local Spark session and loads the trained model.

Docker Compose uses a health check to verify FastAPI availability before starting Streamlit.

Streamlit communicates directly with FastAPI using the internal Docker service address:

```text
http://fastapi:8000
```

## Repository Structure

```text
nyc-ride-demand-forecasting/
├── data/
│   └── reference/
│       └── taxi_zone_lookup.csv
├── docs/
│   └── Project documentation and design notes
├── scripts/
│   └── Utility and execution scripts
├── src/
│   ├── deployment/
│   │   ├── main.py
│   │   └── streamlit_app.py
│   ├── ingestion/
│   │   ├── read_trips.py
│   │   └── read_trips2.py
│   ├── modeling/
│   │   └── train_baseline.py
│   └── processing/
│       ├── aggregate_demand.py
│       └── aggregate_demand_batched.py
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

The following directories and files are generated locally and excluded from GitHub:

```text
data/raw/
data/processed/
spark-warehouse/
checkpoints/
mlruns/
mlartifacts/
mlflow.db
```

The taxi zone lookup CSV is included in the repository because it is required by the Streamlit dashboard.

## Running the Project

### Prerequisites

- Git
- Docker Desktop
- Docker Compose
- Sufficient disk space for the dataset and generated files

Run all commands from the project root directory.

### Step 1: Clone the Repository

```powershell
git clone https://github.com/shreyakaushik11/nyc-ride-demand-forecasting.git
```

```powershell
cd nyc-ride-demand-forecasting
```

### Step 2: Validate Docker Compose

```powershell
docker compose config --quiet
```

### Step 3: Build the Docker Image

```powershell
docker compose build spark
```

### Step 4: Start MLflow

```powershell
docker compose up -d mlflow
```

Open the MLflow interface:

[http://localhost:5001](http://localhost:5001)

### Step 5: Verify Spark

```powershell
docker compose run --rm spark python tests/test_spark.py
```

### Step 6: Download the Dataset

Download the selected 24 HVFHV monthly Parquet files from the official NYC TLC Trip Record Data website.

Place the downloaded files in:

```text
data/raw/
```

### Step 7: Run Multi-Month Ingestion

```powershell
docker compose run --rm spark python src/ingestion/read_trips2.py
```

### Step 8: Run Demand Aggregation

```powershell
docker compose run --rm spark python src/processing/aggregate_demand.py
```

The aggregated demand dataset is saved at:

```text
data/processed/demand/
```

### Optional: Run Batched Aggregation

```powershell
docker compose run --rm spark python src/processing/aggregate_demand_batched.py
```

The alternative aggregated dataset is saved at:

```text
data/processed/demand_batched/
```

The primary training pipeline uses `data/processed/demand/` by default.

### Step 9: Train the Spark ML Model

```powershell
docker compose run --rm spark python src/modeling/train_baseline.py
```

The trained model is saved at:

```text
data/processed/baseline_model_multimonth/
```

Model parameters, evaluation metrics, and model artifacts are recorded in MLflow.

### Step 10: Launch the Application

After the model has been trained, start the deployment services:

```powershell
docker compose up -d mlflow fastapi streamlit
```

Check the running containers:

```powershell
docker compose ps
```

### Step 11: Access the Application

| Application | URL |
|---|---|
| MLflow | [http://localhost:5001](http://localhost:5001) |
| FastAPI Health Check | [http://localhost:8000/health](http://localhost:8000/health) |
| FastAPI Swagger UI | [http://localhost:8000/docs](http://localhost:8000/docs) |
| Streamlit Dashboard | [http://localhost:8501](http://localhost:8501) |

### Running with an Existing Trained Model

If a compatible trained model is already available, downloading the raw dataset, aggregating the data, and training the model are not required for prediction-only use.

Place the complete saved model folder, including its `metadata` and `stages` directories, at:

```text
data/processed/baseline_model_multimonth/
```

Build the Docker image if necessary and start the deployment services.

```powershell
docker compose build spark
docker compose up -d mlflow fastapi streamlit
```

### Troubleshooting

View FastAPI logs:

```powershell
docker compose logs --tail=100 fastapi
```

View Streamlit logs:

```powershell
docker compose logs --tail=100 streamlit
```

### Stop the Application

```powershell
docker compose stop
```

This stops the project containers without deleting the MLflow volume or locally generated datasets and models.

## Testing and Validation

The following checks were completed during development:

- [x] Spark environment verification
- [x] Multi-month Parquet ingestion
- [x] Raw trip record cleaning
- [x] Hourly demand aggregation
- [x] Alternative batched aggregation
- [x] Aggregation equivalence verification
- [x] Spark ML model training
- [x] MAE and RMSE evaluation
- [x] MLflow experiment tracking
- [x] Saved model loading
- [x] FastAPI health endpoint
- [x] FastAPI prediction endpoint
- [x] Invalid location ID validation
- [x] Timezone consistency testing
- [x] Model retraining and evaluation
- [x] Streamlit dashboard testing
- [x] Borough and taxi zone selection
- [x] Docker Compose deployment
- [x] End-to-end application testing

Comprehensive automated unit tests, integration tests, and daylight-saving transition edge-case testing remain future work.

## Team Contributions

### Shreya Kaushik

- Created the GitHub repository and initial project structure.
- Configured the Python, Spark, Docker, and MLflow environments.
- Downloaded and validated the multi-month HVFHV dataset.
- Developed the Spark ML Linear Regression baseline model.
- Implemented feature engineering and chronological training and testing.
- Configured MLflow experiment tracking and model evaluation.
- Identified and corrected timezone inconsistencies across training and deployment.
- Retrained the model and compared evaluation metrics.
- Corrected and verified the alternative batched aggregation pipeline.
- Integrated FastAPI and Streamlit into Docker Compose.
- Enhanced the Streamlit dashboard with borough and taxi zone selection.
- Added dataset statistics and model performance information to the dashboard.
- Performed end-to-end application testing and maintained project documentation.

### Anurag

- Developed the multi-month Spark data ingestion pipeline.
- Implemented raw trip data cleaning and validation.
- Developed and maintained the hourly demand aggregation workflow.
- Prepared the processed demand dataset for machine learning.
- Contributed to the data processing workflow and schema consistency.

### Shreyanka

- Developed the FastAPI prediction service.
- Integrated the trained Spark ML pipeline with the prediction API.
- Developed the initial interactive Streamlit dashboard.
- Implemented communication between Streamlit and FastAPI.
- Developed the alternative monthly batched aggregation approach.
- Contributed to application deployment and dashboard development.

## Limitations

- Linear Regression is used as a simple and interpretable baseline model.
- The model uses a limited set of time-based and location-based features.
- Weather, holidays, special events, and recent demand history are not explicitly included.
- The model may not capture complex nonlinear demand patterns or peak-hour behavior.
- The selected monthly dataset contains gaps in time coverage.
- Zero-demand combinations of pickup hour and location are not explicitly generated.
- Predictions estimate recorded HVFHV pickups rather than all potential ride requests or unmet demand.
- Spark is executed in local mode rather than a multi-node distributed cluster.
- Comprehensive automated testing and distributed performance benchmarking have not yet been completed.

## Future Work

- Add cyclical time-based features to improve the representation of hourly and weekly demand patterns.
- Incorporate lag features and rolling-window demand statistics while preventing data leakage.
- Include weather, holiday, and special-event information.
- Explore additional Spark ML models, including Random Forest and Gradient-Boosted Trees.
- Compare candidate models using consistent chronological evaluation and MLflow experiment tracking.
- Evaluate prediction performance across different boroughs, locations, and time periods.
- Include zero-demand records where appropriate.
- Add interactive maps and hourly demand visualizations to the Streamlit dashboard.
- Implement automated data-quality checks, unit tests, and integration tests.
- Explore distributed Spark execution across multiple workers.
- Implement model registration, performance monitoring, and automated retraining.

## Business Relevance

Ride demand forecasting can help transportation planners and ride-service operators:

- Identify locations with high expected ride demand.
- Improve driver and vehicle allocation.
- Support transportation planning.
- Prepare resources for expected demand.
- Make data-driven operational decisions.

The project demonstrates how large-scale historical trip data can be transformed into an interactive machine learning application using big data processing and model deployment technologies.

## Conclusion

This project demonstrates an end-to-end big data and machine learning workflow using approximately 494.3 million valid NYC HVFHV trip records.

Apache Spark was used to transform 12.02 GB of raw Parquet data into approximately 11.50 MB of aggregated hourly demand data. Two aggregation approaches were implemented and verified to produce identical results.

A Spark ML Linear Regression model was trained and evaluated using MLflow, achieving a final MAE of 52.5816 and RMSE of 97.7055.

The trained model was successfully integrated with FastAPI and an interactive Streamlit dashboard. Docker Compose provides a consistent environment for running the project services.

The implementation provides a foundation for future improvements in demand forecasting, distributed data processing, and machine learning deployment.

## Collaboration Guidelines

- Do not commit raw or processed datasets.
- Do not commit locally generated models or experiment artifacts.
- Keep the taxi zone lookup reference file in version control.
- Pull the latest changes before starting new work.
- Use branches for new features and fixes.
- Open pull requests before merging changes into `main`.
- Coordinate before editing shared files.
- Keep commits focused and descriptive.
- Review pull requests when possible.
- Preserve the processed-data schema when modifying the pipeline.