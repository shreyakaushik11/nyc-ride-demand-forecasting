from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = str(
    PROJECT_ROOT / "data" / "processed" / "baseline_model_multimonth"
)


app = FastAPI(
    title="NYC Ride Demand Prediction API",
    description="Predicts hourly NYC ride demand by pickup location.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    pickup_hour: datetime
    pickup_location_id: int


class PredictionResponse(BaseModel):
    pickup_hour: datetime
    pickup_location_id: int
    predicted_trip_count: float


spark = (
    SparkSession.builder
    .appName("NYCRideDemandFastAPI")
    .master("local[2]")
    .config("spark.sql.session.timeZone", "America/New_York")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

model = PipelineModel.load(MODEL_PATH)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "baseline_model_multimonth",
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict_demand(request: PredictionRequest):
    if request.pickup_location_id < 1:
        raise HTTPException(
            status_code=400,
            detail="pickup_location_id must be positive.",
        )

    input_df = spark.createDataFrame(
        [
            (
                request.pickup_hour,
                request.pickup_location_id,
            )
        ],
        [
            "pickup_hour",
            "pickup_location_id",
        ],
    )

    model_input = (
        input_df
        .withColumn(
            "label",
            F.lit(0.0),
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

    try:
        prediction_row = (
            model
            .transform(model_input)
            .select("prediction")
            .first()
        )

        predicted_value = max(
            0.0,
            float(prediction_row["prediction"]),
        )

        return PredictionResponse(
            pickup_hour=request.pickup_hour,
            pickup_location_id=request.pickup_location_id,
            predicted_trip_count=predicted_value,
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {error}",
        ) from error


@app.on_event("shutdown")
def shutdown_event():
    spark.stop()