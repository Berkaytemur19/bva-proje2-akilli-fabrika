"""Öğrenci 3 — B1/B2: CSV vs Parquet (Spark), S/M/L.

  B1  : telemetri oku + makine×gün aggregation (4 sensör: avg/std/max)  → noop
  B2a : tek sütun (vibration) ortalaması   → column pruning
  B2b : machineID = 7 filtresi + count     → predicate pushdown
  Ayrıca explain() çıktıları: reports/results/explain_ornekleri.txt

Çalıştır:  python -m src.ogrenci3_spark_aggregation.benchmark_formats [S M L]
"""
import sys

from pyspark.sql import functions as F

from src.common.io import read_csv
from src.common.paths import RESULTS, SCALED, load_config
from src.common.spark_session import get_spark
from src.common.timing import log_result, measure


def read_tel(spark, size, fmt):
    p = SCALED / size / fmt / "telemetry"
    return spark.read.parquet(str(p)) if fmt == "parquet" else read_csv(spark, p, "telemetry")


def agg_machine_day(df, sensors):
    aggs = []
    for s in sensors:
        aggs += [F.avg(s).alias(f"{s}_avg"), F.stddev(s).alias(f"{s}_std"), F.max(s).alias(f"{s}_max")]
    return df.groupBy("machineID", F.to_date("datetime").alias("day")).agg(*aggs)


def main(sizes):
    cfg = load_config()
    sensors = cfg["dataset"]["sensors"]
    spark = get_spark("bench-formats")
    explain_lines = []
    for size in sizes:
        n = spark.read.parquet(str(SCALED / size / "parquet" / "telemetry")).count()
        for fmt in ("csv", "parquet"):
            tests = {
                "B1_okuma_aggregation": ("makine×gün agg (noop)",
                                         lambda: agg_machine_day(read_tel(spark, size, fmt), sensors)
                                         .write.format("noop").mode("overwrite").save()),
                "B2a_column_pruning": ("tek sütun avg(vibration)",
                                       lambda: read_tel(spark, size, fmt).select(F.avg("vibration")).collect()),
                "B2b_predicate_pushdown": ("machineID=7 filtre + count",
                                           lambda: read_tel(spark, size, fmt).filter(F.col("machineID") == 7).count()),
            }
            for deney, (islem, fn) in tests.items():
                med, mn, mx, mem, _ = measure(fn, spark=spark)
                log_result({"deney": deney, "boyut": size, "satir_sayisi": n, "format": fmt, "motor": "spark",
                            "islem": islem, "tekrar": 3, "sure_sn": round(med, 3), "sure_min": round(mn, 3),
                            "sure_max": round(mx, 3), "bellek_mb": round(mem, 1)}, spark=spark)
                print(f"{size} {fmt:7s} {deney:24s} medyan={med:6.2f}s  (min {mn:.2f} / max {mx:.2f})")
            if size == sizes[-1]:
                q = read_tel(spark, size, fmt).filter(F.col("machineID") == 7).select("datetime", "vibration")
                plan = q._jdf.queryExecution().executedPlan().toString()
                explain_lines.append(f"===== {fmt.upper()} — filter(machineID=7).select(datetime, vibration) [{size}]\n{plan}\n")
    (RESULTS / "explain_ornekleri.txt").write_text("\n".join(explain_lines), encoding="utf-8")
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:] or list(load_config()["sizes"].keys()))
