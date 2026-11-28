from pyspark.sql import SparkSession
from pyspark.sql import functions as F


INPUT_PATH = "data/raw/fhvhv_tripdata_2025-01.parquet"
OUTPUT_PATH = "data/processed/demand_2025_01"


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