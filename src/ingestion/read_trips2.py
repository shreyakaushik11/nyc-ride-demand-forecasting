from pathlib import Path
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def create_spark_session(app_name: str = "NYCRideDemandPipeline") -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_raw_trips(spark: SparkSession, raw_dir: str) -> DataFrame:
    """Read and clean all monthly FHVHV Parquet files in raw_dir."""
    parquet_glob = str(Path(raw_dir) / "*.parquet")

    return (
        spark.read.parquet(parquet_glob)
        .select(
            F.col("pickup_datetime").cast("timestamp").alias("pickup_datetime"),
            F.col("PULocationID").cast("int").alias("pickup_location_id"),
        )
        .where(
            F.col("pickup_datetime").isNotNull()
            & F.col("pickup_location_id").isNotNull()
        )
    )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    raw_path = str(project_root / "data" / "raw")

    spark = create_spark_session("NYCRideDemandIngestion")
    trips_df = read_raw_trips(spark, raw_path)

    print(f"Total valid raw trips across all monthly files: {trips_df.count()}")
    trips_df.printSchema()
    trips_df.show(10, truncate=False)

    spark.stop()