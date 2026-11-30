import sys
from pathlib import Path
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Allow imports from src/ when running directly as a script
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ingestion.read_trips2 import create_spark_session, read_raw_trips


def aggregate_hourly_demand(trips_df: DataFrame) -> DataFrame:
    """Aggregate raw trips into hourly total trip counts and active zone counts."""
    return (
        trips_df
        .withColumn("pickup_hour", F.date_trunc("hour", F.col("pickup_datetime")))
        .groupBy("pickup_hour")
        .agg(
            F.countDistinct("pickup_location_id").alias("pickup_location_id"),
            F.count("*").alias("trip_count"),
        )
        .select("pickup_hour", "pickup_location_id", "trip_count")
    )


def run_pipeline(raw_dir: str, output_dir: str) -> None:
    spark = create_spark_session("NYCRideDemandAggregation")

    trips_df = read_raw_trips(spark, raw_dir)
    demand_df = aggregate_hourly_demand(trips_df)

    print(f"Aggregated demand rows: {demand_df.count()}")
    demand_df.printSchema()
    demand_df.orderBy("pickup_hour", "pickup_location_id").show(truncate=False)

    (
        demand_df
        .orderBy("pickup_hour", "pickup_location_id")
        .write
        .mode("overwrite")
        .parquet(output_dir)
    )

    print(f"Saved aggregated demand dataset to: {output_dir}")
    spark.stop()


if __name__ == "__main__":
    raw_data_dir = str(PROJECT_ROOT / "data" / "raw")
    processed_output_dir = str(PROJECT_ROOT / "data" / "processed" / "demand")
    run_pipeline(raw_data_dir, processed_output_dir)