from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator


INPUT_PATH = "data/processed/demand_2025_01"
MODEL_PATH = "data/processed/baseline_model_2025_01"
CUTOFF_DATE = "2025-01-25"


spark = (
    SparkSession.builder
    .appName("NYCRideDemandBaselineModel")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


demand = (
    spark.read.parquet(INPUT_PATH)
    .select(
        "pickup_hour",
        "pickup_location_id",
        "trip_count"
    )
    .where(
        F.col("pickup_hour").isNotNull()
        & F.col("pickup_location_id").isNotNull()
        & F.col("trip_count").isNotNull()
    )
)


features = (
    demand
    .withColumn("label", F.col("trip_count").cast("double"))
    .withColumn(
        "hour_of_day",
        F.hour("pickup_hour").cast("double")
    )
    .withColumn(
        "day_of_week",
        F.dayofweek("pickup_hour").cast("double")
    )
    .withColumn(
        "day_of_month",
        F.dayofmonth("pickup_hour").cast("double")
    )
    .withColumn(
        "week_of_year",
        F.weekofyear("pickup_hour").cast("double")
    )
    .withColumn(
        "month",
        F.month("pickup_hour").cast("double")
    )
    .withColumn(
        "pickup_location",
        F.col("pickup_location_id").cast("string")
    )
)


train_data = features.filter(
    F.col("pickup_hour") < F.to_timestamp(F.lit(CUTOFF_DATE))
)

test_data = features.filter(
    F.col("pickup_hour") >= F.to_timestamp(F.lit(CUTOFF_DATE))
)


location_indexer = StringIndexer(
    inputCol="pickup_location",
    outputCol="location_index",
    handleInvalid="keep"
)

location_encoder = OneHotEncoder(
    inputCols=["location_index"],
    outputCols=["location_vector"]
)

assembler = VectorAssembler(
    inputCols=[
        "hour_of_day",
        "day_of_week",
        "day_of_month",
        "week_of_year",
        "month",
        "location_vector",
    ],
    outputCol="features"
)

regressor = RandomForestRegressor(
    featuresCol="features",
    labelCol="label",
    numTrees=50,
    maxDepth=10,
    seed=42
)

pipeline = Pipeline(
    stages=[
        location_indexer,
        location_encoder,
        assembler,
        regressor,
    ]
)


print("Training rows:", train_data.count())
print("Testing rows:", test_data.count())

model = pipeline.fit(train_data)

predictions = model.transform(test_data)


mae_evaluator = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="mae"
)

rmse_evaluator = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="rmse"
)

mae = mae_evaluator.evaluate(predictions)
rmse = rmse_evaluator.evaluate(predictions)

print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

print("Sample predictions:")
(
    predictions
    .select(
        "pickup_hour",
        "pickup_location_id",
        "label",
        "prediction"
    )
    .orderBy("pickup_hour", "pickup_location_id")
    .show(20, truncate=False)
)


model.write() \
    .overwrite() \
    .save(MODEL_PATH)

print(f"Model saved to: {MODEL_PATH}")


spark.stop()