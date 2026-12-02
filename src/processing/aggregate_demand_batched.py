from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "demand"


def create_spark_session():
    return (
        SparkSession.builder
        .appName("NYCRideDemandBatchedAggregation")
        .master("local[2]")
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )


def process_one_file(spark, input_file, write_mode):
    print(f"Processing: {input_file.name}")

    trips = (
        spark.read.parquet(str(input_file))
        .select(
            F.col("pickup_datetime")
            .cast("timestamp")
            .alias("pickup_datetime"),
            F.col("PULocationID")
            .cast("int")
            .alias("pickup_location_id"),
        )
        .where(
            F.col("pickup_datetime").isNotNull()
            & F.col("pickup_location_id").isNotNull()
        )
    )

    demand = (
        trips
        .withColumn(
            "pickup_hour",
            F.date_trunc("hour", F.col("pickup_datetime")),
        )
        .groupBy("pickup_hour", "pickup_location_id")
        .agg(F.count("*").alias("trip_count"))
        .select(
            "pickup_hour",
            "pickup_location_id",
            "trip_count",
        )
    )

    demand.write.mode(write_mode).parquet(str(OUTPUT_DIR))
    print(f"Finished: {input_file.name}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_files = sorted(RAW_DIR.glob("*.parquet"))

    if not input_files:
        raise FileNotFoundError(
            f"No Parquet files found in {RAW_DIR}"
        )

    print(f"Found {len(input_files)} Parquet files.")

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    try:
        for index, input_file in enumerate(input_files):
            write_mode = "overwrite" if index == 0 else "append"
            process_one_file(spark, input_file, write_mode)

        print(f"Demand data saved to: {OUTPUT_DIR}")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()