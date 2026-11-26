"""Tek tip Spark oturumu.

Çalıştır:  python -m src.common.spark_session   → sürümleri yazdırır ve küçük bir test yapar.
"""
import os
import sys

from pyspark.sql import SparkSession

from src.common.paths import load_config

# Windows'ta Spark'ın işçi süreçleri doğru Python'u kullansın (venv)
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

# Windows: Java ve winutils yolları sadece bu süreç için ayarlanır (sistem ayarı değişmez).
# Yollar config.yaml → env bölümünde; sistemde zaten tanımlıysa ona dokunulmaz.
if os.name == "nt":
    _env = load_config().get("env", {})
    for _key in ("JAVA_HOME", "HADOOP_HOME"):
        if not os.environ.get(_key) and _env.get(_key) and os.path.isdir(_env[_key]):
            os.environ[_key] = _env[_key]
    if os.environ.get("HADOOP_HOME"):
        _bin = os.path.join(os.environ["HADOOP_HOME"], "bin")
        if _bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + _bin


def get_spark(app_suffix: str = "", **extra_conf) -> SparkSession:
    cfg = load_config()["spark"]
    builder = (
        SparkSession.builder.appName(cfg["app_name"] + (f"-{app_suffix}" if app_suffix else ""))
        .master(cfg["master"])
        .config("spark.driver.memory", cfg["driver_memory"])
        .config("spark.sql.shuffle.partitions", cfg["shuffle_partitions"])
        .config("spark.sql.session.timeZone", cfg["timezone"])
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    )
    for k, v in extra_conf.items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(cfg["log_level"])
    return spark


def java_version(spark: SparkSession) -> str:
    return spark.sparkContext._jvm.java.lang.System.getProperty("java.version")


if __name__ == "__main__":
    import tempfile

    spark = get_spark("test")
    print(f"Spark sürümü : {spark.version}")
    print(f"Java sürümü  : {java_version(spark)}")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"Spark UI     : {spark.sparkContext.uiWebUrl}")

    df = spark.createDataFrame(
        [(1, "volt", 170.5), (1, "volt", 172.1), (2, "volt", 168.0), (2, "vibration", 40.2)],
        ["machineID", "sensor", "value"],
    )
    df.groupBy("machineID").avg("value").orderBy("machineID").show()

    # Parquet yazma/okuma testi (Windows'ta winutils sorunu varsa burada patlar)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "test.parquet")
        df.write.mode("overwrite").parquet(out)
        print("Parquet yazma/okuma testi: OK, satır =", spark.read.parquet(out).count())

    spark.stop()
