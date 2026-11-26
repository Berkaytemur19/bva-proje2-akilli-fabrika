"""Öğrenci 2 — Kontrollü hata enjeksiyonu.

Azure PdM neredeyse temiz olduğu için, kalite pipeline'ını ÖLÇEBİLMEK amacıyla orijinal telemetrinin
bir kopyasına bilinen oranlarda hata eklenir. Her bozulan satır `inj_type` sütunuyla işaretlenir
(ground truth) → pipeline'ın tespit oranı (recall) ve doğruluğu (precision) ölçülebilir.

  null       : rastgele sensör hücreleri boş            (%2 hücre)
  gap        : 5 makinede 6–12 saatlik ardışık satır kaybı
  noise      : 10 makinenin titreşimine ek Gauss gürültüsü
  spike      : %0,5 satırda bir sensör 5–10 kat
  impossible : %0,2 satırda fiziksel olarak imkânsız değer (negatif basınç/devir, 1000+ volt)
  stuck      : 3 makinede 24 saat boyunca sensör donması (sabit değer)
  duplicate  : %0,5 satır tekrar

Çalıştır:  python -m src.ogrenci2_veri_kalitesi.inject_errors [boyut=M]
Çıktı   :  data/silver/<boyut>_dirty/telemetry  +  reports/results/enjeksiyon_ozeti.json
"""
import json
import random
import sys

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.common.paths import RESULTS, SCALED, SILVER, load_config
from src.common.spark_session import get_spark


def inject(spark, df, cfg):
    inj, sensors, seed = cfg["inject"], cfg["dataset"]["sensors"], cfg["seed"]
    rng = random.Random(seed)
    machines = sorted(r.machineID for r in df.select("machineID").distinct().collect())
    df = df.withColumn("inj_type", F.lit(None).cast("string"))
    summary = {}

    # stuck: seçilen makinelerde tüm sensörler 24 saat boyunca ilk değerinde kalır
    stuck_m = rng.sample(machines, inj["stuck_machines"])
    w = Window.partitionBy("machineID").orderBy("datetime")
    df = df.withColumn("_rn", F.row_number().over(w))
    starts = {m: rng.randint(200, 8000) for m in stuck_m}
    cond_stuck = F.lit(False)
    for m, s in starts.items():
        cond_stuck = cond_stuck | ((F.col("machineID") == m) & F.col("_rn").between(s, s + inj["stuck_hours"] - 1))
    w_first = Window.partitionBy("machineID", F.when(cond_stuck, 1)).orderBy("datetime")
    for s in sensors:
        df = df.withColumn(s, F.when(cond_stuck, F.first(s).over(w_first)).otherwise(F.col(s)))
    df = df.withColumn("inj_type", F.when(cond_stuck, "stuck").otherwise(F.col("inj_type")))
    summary["stuck"] = {"makine": stuck_m, "saat": inj["stuck_hours"], "satir": len(stuck_m) * inj["stuck_hours"]}

    # noise: seçilen makinelerin titreşimine sürekli gürültü (satır bazında değil, makine bazında tespit edilir)
    noise_m = rng.sample([m for m in machines if m not in stuck_m], inj["noise_machines"])
    vib_std = df.agg(F.stddev(inj["noise_sensor"])).first()[0]
    df = df.withColumn(inj["noise_sensor"], F.when(F.col("machineID").isin(noise_m),
                       F.col(inj["noise_sensor"]) + F.randn(seed + 1) * inj["noise_sigma_ratio"] * vib_std)
                       .otherwise(F.col(inj["noise_sensor"])))
    summary["noise"] = {"makine": noise_m, "sensor": inj["noise_sensor"]}

    # ÖNEMLİ: rand() deterministik değildir; Spark aynı ifadeyi planın farklı yerlerinde ayrı ayrı
    # hesaplayabilir → değer değişen satır ile etiketlenen satır farklı olur. Bu yüzden tüm rastgele
    # sayılar ÖNCE sütun olarak üretilir ve localCheckpoint ile sabitlenir (bir kez hesaplanır).
    df = (df.withColumn("_r", F.rand(seed + 2))
            .withColumn("_pick", (F.rand(seed + 3) * len(sensors)).cast("int"))
            .withColumn("_factor", F.lit(inj["spike_factor"][0]) + F.rand(seed + 4) * (inj["spike_factor"][1] - inj["spike_factor"][0])))
    for i in range(len(sensors)):
        df = df.withColumn(f"_rn{i}", F.rand(seed + 10 + i))
    df = df.localCheckpoint(eager=True)

    # spike / impossible: rastgele satırlar, rastgele sensör
    r, pick, factor = F.col("_r"), F.col("_pick"), F.col("_factor")
    clean_row = F.col("inj_type").isNull()
    is_spike = clean_row & (r < inj["spike_rate"])
    is_imp = clean_row & (r >= inj["spike_rate"]) & (r < inj["spike_rate"] + inj["impossible_rate"])
    imp_val = {"volt": F.lit(1500.0), "rotate": -F.col("rotate"), "pressure": -F.col("pressure"), "vibration": -F.col("vibration")}
    df = df.withColumn("_spike", is_spike).withColumn("_imp", is_imp)
    for i, s in enumerate(sensors):
        df = df.withColumn(s, F.when(F.col("_spike") & (pick == i), F.col(s) * factor)
                              .when(F.col("_imp") & (pick == i), imp_val[s]).otherwise(F.col(s)))
    df = df.withColumn("inj_type", F.when(F.col("_spike"), "spike").when(F.col("_imp"), "impossible").otherwise(F.col("inj_type")))
    df = df.drop("_r", "_pick", "_factor", "_spike", "_imp")

    # null: hücre bazında (sadece henüz bozulmamış satırlarda)
    null_any = F.lit(False)
    for i, s in enumerate(sensors):
        cond = F.col("inj_type").isNull() & (F.col(f"_rn{i}") < inj["null_cell_rate"])
        df = df.withColumn(f"_n{i}", cond)
        null_any = null_any | F.col(f"_n{i}")
    for i, s in enumerate(sensors):
        df = df.withColumn(s, F.when(F.col(f"_n{i}"), None).otherwise(F.col(s)))
    df = df.withColumn("inj_type", F.when(null_any, "null").otherwise(F.col("inj_type")))
    df = df.drop(*[f"_n{i}" for i in range(len(sensors))], *[f"_rn{i}" for i in range(len(sensors))])

    # gap: seçilen makinelerde ardışık saatler silinir
    gap_m = rng.sample([m for m in machines if m not in stuck_m], inj["gap_machines"])
    gaps = {m: (rng.randint(300, 8000), rng.randint(*inj["gap_hours"])) for m in gap_m}
    cond_gap = F.lit(False)
    for m, (s, L) in gaps.items():
        cond_gap = cond_gap | ((F.col("machineID") == m) & F.col("_rn").between(s, s + L - 1))
    df = df.filter(~cond_gap)
    summary["gap"] = {"makine_baslangic_uzunluk": {str(m): v for m, v in gaps.items()},
                      "silinen_satir": sum(L for _, L in gaps.values())}

    # duplicate: rastgele satırların kopyası eklenir
    dup = df.filter(F.rand(seed + 20) < inj["duplicate_rate"]).withColumn("inj_type", F.lit("duplicate"))
    df = df.drop("_rn").unionByName(dup.drop("_rn"))
    return df, summary


def main(size="M"):
    cfg = load_config()
    spark = get_spark("inject")
    tel = spark.read.parquet(str(SCALED / size / "parquet" / "telemetry"))
    dirty, summary = inject(spark, tel, cfg)
    out = SILVER / f"{size}_dirty" / "telemetry"
    dirty.write.mode("overwrite").parquet(str(out))
    d = spark.read.parquet(str(out))
    counts = {r["inj_type"] or "temiz": r["count"] for r in d.groupBy("inj_type").count().collect()}
    summary.update({"boyut": size, "orijinal_satir": tel.count(), "kirli_satir": d.count(), "inj_type_sayilari": counts})
    (RESULTS / "enjeksiyon_ozeti.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    spark.stop()


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["M"]))
