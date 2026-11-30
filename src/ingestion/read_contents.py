from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("ReadProcessedDemand")
    .master("local[*]")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# Point to the folder containing the part-*.parquet files
df = spark.read.parquet("../../data/processed/demand_2025_01")

print("Total rows:", df.count())
df.printSchema()
df.orderBy("pickup_hour", "pickup_location_id").show(20, truncate=False)

spark.stop()