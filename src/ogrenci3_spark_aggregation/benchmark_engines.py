"""Öğrenci 3 — B3: Pandas vs Spark, aynı işlem (Parquet oku + makine×gün aggregation), S/M/L.

Pandas tek çekirdek + tüm veri RAM'de; Spark çok çekirdek + JVM/planlama/task maliyeti.
Pandas ölçümleri Spark başlamadan ÖNCE yapılır ki bellek ölçümüne JVM karışmasın.

Çalıştır:  python -m src.ogrenci3_spark_aggregation.benchmark_engines [S M L]
"""
import sys

import pandas as pd

from src.common.paths import SCALED, load_config
from src.common.timing import log_result, measure
from src.ogrenci3_spark_aggregation.benchmark_formats import agg_machine_day


def pandas_job(size, sensors):
    df = pd.read_parquet(SCALED / size / "parquet" / "telemetry")
    df["day"] = df["datetime"].dt.date
    out = df.groupby(["machineID", "day"])[sensors].agg(["mean", "std", "max"])
    return len(out)


def main(sizes):
    cfg = load_config()
    sensors = cfg["dataset"]["sensors"]
    counts = {}
    for size in sizes:  # 1) pandas (JVM yok)
        counts[size] = len(pd.read_parquet(SCALED / size / "parquet" / "telemetry", columns=["machineID"]))
        med, mn, mx, mem, groups = measure(lambda: pandas_job(size, sensors))
        log_result({"deney": "B3_motor", "boyut": size, "satir_sayisi": counts[size], "format": "parquet",
                    "motor": "pandas", "islem": "oku + makine×gün agg", "tekrar": 3, "sure_sn": round(med, 3),
                    "sure_min": round(mn, 3), "sure_max": round(mx, 3), "bellek_mb": round(mem, 1)})
        print(f"pandas {size}: medyan={med:.2f}s  tepe bellek={mem:.0f} MB  grup={groups}")

    from src.common.spark_session import get_spark  # 2) spark
    spark = get_spark("bench-engines")
    for size in sizes:
        def spark_job():
            df = spark.read.parquet(str(SCALED / size / "parquet" / "telemetry"))
            return agg_machine_day(df, sensors).count()
        med, mn, mx, mem, groups = measure(spark_job, spark=spark)
        log_result({"deney": "B3_motor", "boyut": size, "satir_sayisi": counts[size], "format": "parquet",
                    "motor": "spark", "islem": "oku + makine×gün agg", "tekrar": 3, "sure_sn": round(med, 3),
                    "sure_min": round(mn, 3), "sure_max": round(mx, 3), "bellek_mb": round(mem, 1)}, spark=spark)
        print(f"spark  {size}: medyan={med:.2f}s  tepe bellek={mem:.0f} MB (driver JVM dahil)  grup={groups}")
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:] or list(load_config()["sizes"].keys()))
