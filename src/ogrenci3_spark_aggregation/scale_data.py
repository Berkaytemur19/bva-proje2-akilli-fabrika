"""Öğrenci 3 — Sentetik ölçekleme: S / M / L veri boyutları, her biri CSV ve Parquet.

Yöntem:
  S = orijinalden ilk 12 makine (zaman ekseni bozulmaz)          ~105K telemetri satırı
  M = orijinal 100 makine                                         ~876K
  L = 100 makine × K=6 kopya, yeni machineID = id + k·100          ~5,26M
      kopyalarda (k>0) sensör = sensör · (1 + N(0, σ))  (σ config'de, seed sabit)
      errors/maint/failures aynı ofsetle kopyalanır → etiketler tutarlı kalır.
SINIRLILIK: Kopyalar yeni arıza örüntüsü üretmez; bu ölçekleme ölçeklenebilirlik testi içindir.

Çalıştır:  python -m src.ogrenci3_spark_aggregation.scale_data [S M L]
Çıktı   :  data/scaled/<boyut>/<csv|parquet>/<tablo>/  +  reports/results/olcekleme_boyutlari.csv
"""
import csv
import sys
from functools import reduce

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.common.io import write_csv, write_parquet
from src.common.paths import BRONZE, RESULTS, SCALED, ensure_dirs, load_config
from src.common.spark_session import get_spark
from src.common.timing import dir_size_mb

TABLES = ["telemetry", "errors", "maint", "failures", "machines"]


def build_size(spark, size: str, cfg: dict) -> dict:
    spec = cfg["sizes"][size]
    sensors = cfg["dataset"]["sensors"]
    sigma = cfg["scaling_noise"]["multiplicative_sigma"]
    base = {t: spark.read.parquet(str(BRONZE / t)) for t in TABLES}
    if spec["mode"] == "subset":
        return {t: df.filter(F.col("machineID") <= spec["n_machines"]) for t, df in base.items()}

    out = {}
    for t, df in base.items():
        copies = []
        for k in range(spec["k"]):
            c = df.withColumn("machineID", F.col("machineID") + k * 100)
            if t == "telemetry" and k > 0:
                for i, s in enumerate(sensors):
                    c = c.withColumn(s, F.col(s) * (1 + F.randn(cfg["seed"] + 100 * k + i) * sigma))
            copies.append(c)
        out[t] = reduce(DataFrame.unionByName, copies)
    return out


def main(sizes):
    ensure_dirs()
    cfg = load_config()
    spark = get_spark("scale")
    rows = []
    for size in sizes:
        tables = build_size(spark, size, cfg)
        for t, df in tables.items():
            for fmt in ("parquet", "csv"):
                path = SCALED / size / fmt / t
                small = t != "telemetry"
                d = df.coalesce(1) if small else df
                (write_parquet if fmt == "parquet" else write_csv)(d, path)
            n = spark.read.parquet(str(SCALED / size / "parquet" / t)).count()
            rec = {"boyut": size, "tablo": t, "satir": n,
                   "parquet_mb": round(dir_size_mb(SCALED / size / "parquet" / t), 2),
                   "csv_mb": round(dir_size_mb(SCALED / size / "csv" / t), 2)}
            rows.append(rec)
            print(rec)
    out = RESULTS / "olcekleme_boyutlari.csv"
    existing = []
    if out.exists():
        with open(out, encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if r["boyut"] not in sizes]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["boyut", "tablo", "satir", "parquet_mb", "csv_mb"])
        w.writeheader()
        w.writerows(existing + rows)
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:] or list(load_config()["sizes"].keys()))
