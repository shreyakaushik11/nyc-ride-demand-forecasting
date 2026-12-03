import os

import mlflow
import mlflow.spark

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator


# Multi-month aggregated dataset created by the processing pipeline
INPUT_PATH = "data/processed/demand"

# Location where the trained Spark model will be saved
MODEL_PATH = "data/processed/baseline_model_multimonth"

# Train on data before 2026 and test on 2026 data
CUTOFF_DATE = "2026-01-01"


# Create the Spark session.
# local[*] uses all available CPU cores.
spark = (
    SparkSession.builder
    .appName("NYCRideDemandLinearRegressionBaseline")
    .master("local[*]")
    .config("spark.sql.session.timeZone", "America/New_York")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# Use the MLflow container when running through Docker.
# Use localhost when running directly from the host machine.
mlflow.set_tracking_uri(
    os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5001",
    )
)

mlflow.set_experiment("NYC Ride Demand Baseline")


# Read the hourly aggregated demand dataset
demand = (
    spark.read.parquet(INPUT_PATH)
    .select(
        "pickup_hour",
        "pickup_location_id",
        "trip_count",
    )
    .where(
        F.col("pickup_hour").isNotNull()
        & F.col("pickup_location_id").isNotNull()
        & F.col("trip_count").isNotNull()
    )
)


# Create simple features from the pickup timestamp.
# The model will use time information and pickup location
# to predict the number of trips.
features = (
    demand
    .withColumn(
        "label",
        F.col("trip_count").cast("double"),
    )
    .withColumn(
        "hour_of_day",
        F.hour("pickup_hour").cast("double"),
    )
    .withColumn(
        "day_of_week",
        F.dayofweek("pickup_hour").cast("double"),
    )
    .withColumn(
        "month",
        F.month("pickup_hour").cast("double"),
    )
    .withColumn(
        "pickup_location",
        F.col("pickup_location_id").cast("string"),
    )
)


# Split the data chronologically.
# Earlier data is used for training and later data is used for testing.
cutoff_timestamp = F.to_timestamp(F.lit(CUTOFF_DATE))

train_data = features.filter(
    F.col("pickup_hour") < cutoff_timestamp
)

test_data = features.filter(
    F.col("pickup_hour") >= cutoff_timestamp
)


# Convert pickup locations into categorical features.
location_indexer = StringIndexer(
    inputCol="pickup_location",
    outputCol="location_index",
    handleInvalid="keep",
)

location_encoder = OneHotEncoder(
    inputCols=["location_index"],
    outputCols=["location_vector"],
)


# Combine all model inputs into one feature vector.
assembler = VectorAssembler(
    inputCols=[
        "hour_of_day",
        "day_of_week",
        "month",
        "location_vector",
    ],
    outputCol="features",
)


# Linear regression is simple and easy to explain.
# It learns how each feature is related to trip demand.
regressor = LinearRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=20,
    regParam=0.1,
    elasticNetParam=0.0,
)


# The pipeline runs the preprocessing steps and model training in order.
pipeline = Pipeline(
    stages=[
        location_indexer,
        location_encoder,
        assembler,
        regressor,
    ]
)


# Evaluation metrics for regression
mae_evaluator = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="mae",
)

rmse_evaluator = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="rmse",
)


# Start an MLflow run to record parameters, metrics, and the model
with mlflow.start_run(
    run_name="linear_regression_baseline_multimonth"
):
    train_rows = train_data.count()
    test_rows = test_data.count()

    print("Training rows:", train_rows)
    print("Testing rows:", test_rows)

    # Record model settings in MLflow
    mlflow.log_params(
        {
            "model": "LinearRegression",
            "max_iterations": 20,
            "regularization": 0.1,
            "features": (
                "hour_of_day, day_of_week, month, pickup_location"
            ),
            "training_cutoff": CUTOFF_DATE,
        }
    )

    # Record dataset sizes in MLflow
    mlflow.log_metrics(
        {
            "training_rows": float(train_rows),
            "testing_rows": float(test_rows),
        }
    )

    # Train the complete preprocessing and regression pipeline
    model = pipeline.fit(train_data)

    # Generate predictions for the test period
    predictions = model.transform(test_data)

    # Demand cannot be negative, so replace negative predictions with zero
    predictions = predictions.withColumn(
        "prediction",
        F.greatest(
            F.col("prediction"),
            F.lit(0.0),
        ),
    )

    # Calculate evaluation metrics
    mae = mae_evaluator.evaluate(predictions)
    rmse = rmse_evaluator.evaluate(predictions)

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # Record evaluation metrics in MLflow
    mlflow.log_metrics(
        {
            "mae": mae,
            "rmse": rmse,
        }
    )

    # Display a small sample of predictions
    print("Sample predictions:")

    (
        predictions
        .select(
            "pickup_hour",
            "pickup_location_id",
            "label",
            "prediction",
        )
        .orderBy(
            "pickup_hour",
            "pickup_location_id",
        )
        .show(20, truncate=False)
    )

    # Save the model inside MLflow
    mlflow.spark.log_model(
        model,
        artifact_path="spark_model",
    )

    # Save the model to the local processed-data directory
    model.write().overwrite().save(MODEL_PATH)

    run_id = mlflow.active_run().info.run_id

    print(f"Model saved to: {MODEL_PATH}")
    print(f"MLflow run ID: {run_id}")


# Stop the Spark session
spark.stop()