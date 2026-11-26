"""Öğrenci 5a — Uçtan uca BATCH mimarisi (medallion: bronze → silver → gold → skor → rapor).

  raw CSV ─► bronze (Parquet, ham) ─► silver (Ö2 temizlik) ─► gold (Ö3 özellikler)
          ─► skor (Ö4 eğitilmiş RF, M'de eğitildi) ─► rapor (son saatteki en riskli 10 makine)

Her aşama diske yazarak biter (= Spark action) → aşama süreleri gerçek. Boyut başına tek çalıştırma
(uçtan uca iş dakikalar sürdüğü için); sonuç reports/results/benchmarks.csv (deney=B7_batch).

Çalıştır:  python -m src.ogrenci5_mimari.batch.batch_pipeline [S M L]
"""
import json
import sys
import time

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.common.io import read_csv
from src.common.paths import DATA, RESULTS, SCALED, load_config
from src.common.spark_session import get_spark
from src.common.timing import PeakMemory, log_result
from src.ogrenci2_veri_kalitesi.clean_pipeline import clean
from src.ogrenci3_spark_aggregation.features import build_features

OUT = DATA / "batch"


def run_size(spark, size, cfg, model, meta):
    base = OUT / size
    times = {}

    def stage(name, fn):
        t0 = time.perf_counter()
        fn()
        times[name] = round(time.perf_counter() - t0, 2)
        print(f"  {size} {name:8s} {times[name]:7.2f} sn", flush=True)

    stage("bronze", lambda: read_csv(spark, SCALED / size / "csv" / "telemetry", "telemetry")
          .write.mode("overwrite").parquet(str(base / "bronze")))
    stage("silver", lambda: clean(spark, spark.read.parquet(str(base / "bronze")), cfg)[0]
          .write.mode("overwrite").parquet(str(base / "silver")))
    stage("gold", lambda: build_features(spark, size, cfg, tel_path=base / "silver")
          .write.mode("overwrite").parquet(str(base / "gold")))

    def score():
        g = spark.read.parquet(str(base / "gold")).fillna(0, subset=meta["ozellikler"])
        p = model.transform(g).withColumn("risk", vector_to_array("probability")[1])
        p.select("machineID", "datetime", "risk", "failure_24h").write.mode("overwrite").parquet(str(base / "scores"))
    stage("skor", score)

    def report():
        s = spark.read.parquet(str(base / "scores"))
        last = s.agg(F.max("datetime")).first()[0]
        top = s.filter(F.col("datetime") == last).orderBy(F.desc("risk")).limit(10).toPandas()
        top.to_csv(RESULTS / f"batch_rapor_{size}.csv", index=False)
    stage("rapor", report)
    return times


def main(sizes):
    cfg = load_config()
    spark = get_spark("batch")
    # Tercihen M'de eğitilmiş model; yoksa (ör. sadece S ile kurulum) eldeki ilk model kullanılır.
    m_size = next(s for s in ("M", "L", "S") if (DATA / "models" / f"rf_{s}").exists())
    print(f"Skorlama modeli: rf_{m_size}")
    model = PipelineModel.load(str(DATA / "models" / f"rf_{m_size}"))
    meta = json.load(open(DATA / "models" / f"rf_{m_size}_meta.json"))
    for size in sizes:
        n = spark.read.parquet(str(SCALED / size / "parquet" / "telemetry")).count()
        with PeakMemory() as pm:
            t0 = time.perf_counter()
            times = run_size(spark, size, cfg, model, meta)
            total = time.perf_counter() - t0
        for st, sec in {**times, "toplam": round(total, 2)}.items():
            log_result({"deney": "B7_batch", "boyut": size, "satir_sayisi": n, "format": "csv→parquet",
                        "motor": "spark", "islem": st, "tekrar": 1, "sure_sn": sec,
                        "bellek_mb": round(pm.peak, 1)}, spark=spark)
        print(f"{size}: toplam {total:.1f} sn · {n / total:,.0f} satır/sn · tepe bellek {pm.peak:,.0f} MB")
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:] or ["S", "M", "L"])
