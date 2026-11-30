from pyspark.sql import SparkSession
from pyspark.sql import functions as F


INPUT_PATH = "../../data/raw/fhvhv_tripdata_2025-01.parquet"
OUTPUT_PATH = "../../data/processed/demand_2025_01"


spark = (
    SparkSession.builder
    .appName("NYCRideDemandIngestion")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


trips = (
    spark.read.parquet(INPUT_PATH)
    .select("pickup_datetime", "PULocationID")
    .where(
        F.col("pickup_datetime").isNotNull()
        & F.col("PULocationID").isNotNull()
    )
)


demand = (
    trips
    .withColumn(
        "pickup_hour",
        F.date_trunc("hour", F.col("pickup_datetime"))
    )
    .withColumn(
        "pickup_location_id",
        F.col("PULocationID").cast("int")
    )
    .groupBy("pickup_hour", "pickup_location_id")
    .agg(
        F.count("*").alias("trip_count")
    )
)


print("Input rows:", trips.count())
print("Demand rows:", demand.count())

print("Sample aggregated demand:")
(
    demand
    .orderBy("pickup_hour", "pickup_location_id")
    .show(20, truncate=False)
)


demand.write \
    .mode("overwrite") \
    .parquet(OUTPUT_PATH)

print(f"Output written to: {OUTPUT_PATH}")


spark.stop()

# from pyspark.sql import SparkSession
# from pyspark.sql import functions as F

# INPUT_DIR = "../../data/raw"
# OUTPUT_PATH = "../../data/processed/demand_stream"
# CHECKPOINT_PATH = "../../data/checkpoints/demand_stream"

# spark = (
#     SparkSession.builder
#     .appName("NYCRideDemandStreaming")
#     .master("local[*]")
#     # Keep timestamps in NYC local time without shifting to your local OS timezone
#     .config("spark.sql.session.timeZone", "America/New_York")
#     .getOrCreate()
# )
# spark.sparkContext.setLogLevel("WARN")

# # Infer schema from the existing parquet file in INPUT_DIR
# schema = spark.read.parquet(INPUT_DIR).schema

# trips_stream = (
#     spark.readStream
#     .schema(schema)
#     .option("maxFilesPerTrigger", 1)
#     .parquet(INPUT_DIR)
#     .select(
#         F.col("pickup_datetime").cast("timestamp").alias("pickup_datetime"),
#         F.col("PULocationID").cast("int").alias("pickup_location_id")
#     )
#     .where(
#         F.col("pickup_datetime").isNotNull()
#         & F.col("pickup_location_id").isNotNull()
#     )
# )

# # Watermark now works because pickup_datetime is standard TIMESTAMP
# demand_stream = (
#     trips_stream
#     .withWatermark("pickup_datetime", "1 hour")
#     .groupBy(
#         F.window("pickup_datetime", "1 hour").alias("window"),
#         "pickup_location_id"
#     )
#     .agg(F.count("*").alias("trip_count"))
#     .select(
#         F.col("window.start").alias("pickup_hour"),
#         "pickup_location_id",
#         "trip_count"
#     )
# )

# query = (
#     demand_stream.writeStream
#     .outputMode("append")
#     .format("parquet")
#     .option("path", OUTPUT_PATH)
#     .option("checkpointLocation", CHECKPOINT_PATH)
#     .trigger(availableNow=True)
#     .start()
# )

# query.awaitTermination()
# spark.stop()