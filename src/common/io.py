"""Veri okuma/yazma yardımcıları — şemalar açıkça tanımlı (inferSchema yavaş ve hataya açık)."""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (DoubleType, IntegerType, StringType, StructField,
                               StructType, TimestampType)

SCHEMAS = {
    "telemetry": StructType([
        StructField("datetime", TimestampType()), StructField("machineID", IntegerType()),
        StructField("volt", DoubleType()), StructField("rotate", DoubleType()),
        StructField("pressure", DoubleType()), StructField("vibration", DoubleType()),
    ]),
    "errors": StructType([
        StructField("datetime", TimestampType()), StructField("machineID", IntegerType()),
        StructField("errorID", StringType()),
    ]),
    "maint": StructType([
        StructField("datetime", TimestampType()), StructField("machineID", IntegerType()),
        StructField("comp", StringType()),
    ]),
    "failures": StructType([
        StructField("datetime", TimestampType()), StructField("machineID", IntegerType()),
        StructField("failure", StringType()),
    ]),
    "machines": StructType([
        StructField("machineID", IntegerType()), StructField("model", StringType()),
        StructField("age", IntegerType()),
    ]),
}

TS_FORMAT = "yyyy-MM-dd HH:mm:ss"


def read_csv(spark: SparkSession, path, table: str) -> DataFrame:
    return (spark.read.option("header", True).option("timestampFormat", TS_FORMAT)
            .schema(SCHEMAS[table]).csv(str(path)))


def write_parquet(df: DataFrame, path, mode="overwrite", partition_by=None) -> None:
    w = df.write.mode(mode)
    if partition_by:
        w = w.partitionBy(*partition_by)
    w.parquet(str(path))


def write_csv(df: DataFrame, path, mode="overwrite") -> None:
    df.write.mode(mode).option("header", True).option("timestampFormat", TS_FORMAT).csv(str(path))
