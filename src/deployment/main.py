from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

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

    # Validate the NYC TLC pickup location ID
    if not 1 <= request.pickup_location_id <= 265:
        raise HTTPException(
            status_code=400,
            detail="pickup_location_id must be between 1 and 265.",
        )

    # Interpret timestamps without a timezone as New York local time
    pickup_datetime = request.pickup_hour

    if pickup_datetime.tzinfo is None:
        pickup_datetime = pickup_datetime.replace(
            tzinfo=ZoneInfo("America/New_York")
        )
    else:
        pickup_datetime = pickup_datetime.astimezone(
            ZoneInfo("America/New_York")
        )

    input_df = spark.createDataFrame(
        [
            (
                pickup_datetime,
                request.pickup_location_id,
            )
        ],
        [
            "pickup_hour",
            "pickup_location_id",
        ],
    )

    # Generate the same features used during model training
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

        # Predicted ride demand cannot be negative
        predicted_value = max(
            0.0,
            float(prediction_row["prediction"]),
        )

        return PredictionResponse(
            pickup_hour=pickup_datetime,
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
