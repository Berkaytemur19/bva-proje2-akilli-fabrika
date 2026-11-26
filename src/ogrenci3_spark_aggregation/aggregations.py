"""Öğrenci 3 — Makine / zaman / sensör bazında büyük ölçekli aggregation (descriptive analitik).

  A1 makine × gün sensör özetleri (avg/std/max)                    → data/gold/agg_machine_day/<boyut>
  A2 model × yaş grubu bazında arıza oranı (join + groupBy)          → reports/results/agg_model_yas.csv
  A3 saat-of-day ve haftanın günü profili (zaman bazında)            → reports/results/agg_saat_profili.csv
  A4 arızadan önceki 48s vs normal dönem sensör ortalaması (sensör)  → reports/results/agg_ariza_oncesi_48s.csv
  A5 A2'nin Spark SQL karşılığı — DataFrame API ile aynı sonucu verdiği doğrulanır

Çalıştır:  python -m src.ogrenci3_spark_aggregation.aggregations [boyut=M]
"""
import sys

from pyspark.sql import functions as F

from src.common.paths import GOLD, RESULTS, SCALED, load_config
from src.common.spark_session import get_spark
from src.ogrenci3_spark_aggregation.benchmark_formats import agg_machine_day


def main(size="M"):
    cfg = load_config()
    sensors = cfg["dataset"]["sensors"]
    spark = get_spark("aggregations")
    src = SCALED / size / "parquet"
    tel = spark.read.parquet(str(src / "telemetry"))
    fail = spark.read.parquet(str(src / "failures"))
    mach = spark.read.parquet(str(src / "machines"))

    # A1 — makine × gün
    a1 = agg_machine_day(tel, sensors)
    a1.write.mode("overwrite").parquet(str(GOLD / "agg_machine_day" / size))
    print(f"A1 makine×gün satır: {a1.count():,}")

    # A2 — model × yaş grubu arıza oranı (DataFrame API)
    mach_g = mach.withColumn("yas_grubu", F.when(F.col("age") <= 5, "00-05").when(F.col("age") <= 10, "06-10")
                             .when(F.col("age") <= 15, "11-15").otherwise("16-20"))
    fails_per_m = fail.groupBy("machineID").agg(F.count("*").alias("ariza"))
    a2 = (mach_g.join(fails_per_m, "machineID", "left").fillna({"ariza": 0})
          .groupBy("model", "yas_grubu")
          .agg(F.count("*").alias("makine"), F.sum("ariza").alias("ariza"),
               F.round(F.avg("ariza"), 2).alias("makine_basina_ariza"))
          .orderBy("model", "yas_grubu"))
    a2_pd = a2.toPandas()  # sonuç küçük (≤16 satır) → driver'a çekmek güvenli
    a2_pd.to_csv(RESULTS / "agg_model_yas.csv", index=False)
    print(a2_pd.to_string(index=False))

    # A5 — aynı sorgu Spark SQL ile
    mach_g.createOrReplaceTempView("machines")
    fail.createOrReplaceTempView("failures")
    a5 = spark.sql("""
        SELECT m.model, m.yas_grubu, COUNT(*) AS makine, SUM(COALESCE(f.ariza, 0)) AS ariza,
               ROUND(AVG(COALESCE(f.ariza, 0)), 2) AS makine_basina_ariza
        FROM machines m
        LEFT JOIN (SELECT machineID, COUNT(*) AS ariza FROM failures GROUP BY machineID) f
          ON m.machineID = f.machineID
        GROUP BY m.model, m.yas_grubu
        ORDER BY m.model, m.yas_grubu
    """)
    same = a5.toPandas().equals(a2_pd)
    print(f"A5 Spark SQL sonucu DataFrame API ile aynı mı? {same}")

    # A3 — saat ve haftanın günü profili
    a3 = (tel.withColumn("saat", F.hour("datetime")).withColumn("haftanin_gunu", F.dayofweek("datetime"))
          .groupBy("saat").agg(*[F.round(F.avg(s), 3).alias(s) for s in sensors]).orderBy("saat"))
    a3.toPandas().to_csv(RESULTS / "agg_saat_profili.csv", index=False)

    # A4 — arızadan önceki 48 saat vs normal (range join: telemetri × arıza)
    t = tel.alias("t")
    f = fail.select("machineID", F.col("datetime").alias("fail_time")).alias("f")
    pre = (t.join(f, (F.col("t.machineID") == F.col("f.machineID")) &
                  (F.col("t.datetime") < F.col("f.fail_time")) &
                  (F.col("t.datetime") >= F.col("f.fail_time") - F.expr("INTERVAL 48 HOURS")), "left_semi"))
    normal = t.join(pre.select("machineID", "datetime"), ["machineID", "datetime"], "left_anti")
    rows = []
    for name, d in (("ariza_oncesi_48s", pre), ("normal", normal)):
        r = d.agg(F.count("*").alias("satir"), *[F.round(F.avg(s), 3).alias(s) for s in sensors]).first().asDict()
        r["donem"] = name
        rows.append(r)
    import pandas as pd
    a4 = pd.DataFrame(rows)[["donem", "satir", *sensors]]
    a4.to_csv(RESULTS / "agg_ariza_oncesi_48s.csv", index=False)
    print(a4.to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["M"]))
