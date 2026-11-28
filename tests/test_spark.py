from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("NYCRideDemandSmokeTest")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Spark version:", spark.version)

df = spark.range(5)

print("Row count:", df.count())
df.show()

spark.stop()