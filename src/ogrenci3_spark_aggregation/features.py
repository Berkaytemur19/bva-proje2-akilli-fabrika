"""Öğrenci 3 — Gold katmanı: özellik grupları G1–G5 + etiket failure_24h.

  G1 Ham telemetri   : volt, rotate, pressure, vibration (anlık)
  G2 Zaman penceresi : her sensör için son 3s/24s mean, std, min, max + 24s ortalamadan sapma + 1s fark
  G3 Hata logları    : son 24 saatte error1..error5 sayısı
  G4 Bakım geçmişi   : comp1..comp4 için son değişimden bu yana geçen saat
  G5 Makine bilgisi  : model (one-hot) + age   (broadcast join)
  Etiket             : failure_24h = 1 ⇔ (t, t+24s] içinde aynı makinede arıza

ÖNEMLİ: Özellik pencereleri SADECE geçmişi kapsar (rangeBetween(-W, 0)).
Etiket penceresi bilerek geleceğe bakar (rangeBetween(1, 24s)).

Çalıştır:  python -m src.ogrenci3_spark_aggregation.features [S M L]
Çıktı   :  data/gold/<boyut>/  +  reports/results/benchmarks.csv (B4: özellik üretim süresi)
"""
import sys

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.common.paths import GOLD, SCALED, ensure_dirs, load_config
from src.common.spark_session import get_spark
from src.common.timing import log_result, measure

HOUR = 3600
NO_MAINT_HOURS = 24 * 365  # hiç bakım kaydı yoksa: "çok uzun süre önce" kabul edilir

FEATURE_GROUPS = {}  # build_features doldurur: grup adı → sütun listesi


def feature_groups(cfg: dict) -> dict:
    """Gold'daki özellik sütunlarının gruplara göre listesi (build_features ile aynı adlandırma)."""
    sensors, windows = cfg["dataset"]["sensors"], cfg["features"]["windows_hours"]
    g2 = [f"{s}_{fn}_{W}h" for W in windows for s in sensors for fn in ("mean", "std", "min", "max")]
    g2 += [c for s in sensors for c in (f"{s}_dev24", f"{s}_delta1")]
    return {
        "G1": list(sensors),
        "G2": g2,
        "G3": [f"error{i}_count_24h" for i in range(1, 6)],
        "G4": [f"hours_since_comp{i}" for i in range(1, 5)],
        "G5": ["age"] + [f"is_model{i}" for i in range(1, 5)],
    }


def build_features(spark, size: str, cfg: dict, tel_path=None):
    """tel_path verilirse telemetri oradan okunur (Ö2 kirli/temiz deneyi için)."""
    sensors = cfg["dataset"]["sensors"]
    windows = cfg["features"]["windows_hours"]
    horizon = cfg["label"]["horizon_hours"]
    src = SCALED / size / "parquet"
    tel = spark.read.parquet(str(tel_path or (src / "telemetry"))).select("datetime", "machineID", *sensors)
    err = spark.read.parquet(str(src / "errors"))
    mnt = spark.read.parquet(str(src / "maint"))
    fail = spark.read.parquet(str(src / "failures"))
    mach = spark.read.parquet(str(src / "machines"))

    df = tel.withColumn("ts", F.col("datetime").cast("long"))
    w_order = Window.partitionBy("machineID").orderBy("ts")

    # ---- G2: geçmiş pencere istatistikleri ----
    g2 = []
    for W in windows:
        w = w_order.rangeBetween(-(W - 1) * HOUR, 0)  # son W saat (şimdiki dahil, gelecek yok)
        for s in sensors:
            for fn_name, fn in (("mean", F.avg), ("std", F.stddev), ("min", F.min), ("max", F.max)):
                c = f"{s}_{fn_name}_{W}h"
                df = df.withColumn(c, fn(s).over(w))
                g2.append(c)
    for s in sensors:
        df = df.withColumn(f"{s}_dev24", F.col(s) - F.col(f"{s}_mean_24h"))
        df = df.withColumn(f"{s}_delta1", F.col(s) - F.lag(s, 1).over(w_order))
        g2 += [f"{s}_dev24", f"{s}_delta1"]

    # ---- G3: hata logları (pivot → join → kayan 24s toplam) ----
    err_ids = ["error1", "error2", "error3", "error4", "error5"]
    err_p = err.groupBy("machineID", "datetime").pivot("errorID", err_ids).count()
    df = df.join(err_p, ["machineID", "datetime"], "left").fillna(0, subset=err_ids)
    w24 = w_order.rangeBetween(-(24 - 1) * HOUR, 0)
    g3 = []
    for e in err_ids:
        df = df.withColumn(f"{e}_count_24h", F.sum(e).over(w24))
        g3.append(f"{e}_count_24h")
    df = df.drop(*err_ids)

    # ---- G4: bakım geçmişi (son değişimden bu yana saat) ----
    comps = ["comp1", "comp2", "comp3", "comp4"]
    m_p = (mnt.withColumn("ts", F.col("datetime").cast("long"))
              .groupBy("machineID", "datetime").pivot("comp", comps).agg(F.max("ts")))
    m_p = m_p.select("machineID", "datetime", *[F.col(c).alias(f"m_{c}") for c in comps])
    # Tam dış birleştirme: telemetri saatine denk gelmeyen (ör. 2014) bakım kayıtları da geçmişe girsin
    j = df.join(m_p, ["machineID", "datetime"], "full_outer").withColumn("ts", F.col("datetime").cast("long"))
    w_cum = Window.partitionBy("machineID").orderBy("ts").rowsBetween(Window.unboundedPreceding, 0)
    g4 = []
    for c in comps:
        j = j.withColumn(f"last_{c}", F.last(f"m_{c}", ignorenulls=True).over(w_cum))
        j = j.withColumn(f"hours_since_{c}",
                         F.coalesce((F.col("ts") - F.col(f"last_{c}")) / HOUR, F.lit(float(NO_MAINT_HOURS))))
        g4.append(f"hours_since_{c}")
    df = j.filter(F.col("volt").isNotNull()).drop(*[f"m_{c}" for c in comps], *[f"last_{c}" for c in comps])

    # ---- G5: makine bilgisi (küçük tablo → broadcast join) ----
    models = ["model1", "model2", "model3", "model4"]
    mach_f = mach.select("machineID", "age", *[(F.col("model") == m).cast("int").alias(f"is_{m}") for m in models])
    df = df.join(F.broadcast(mach_f), "machineID", "left")
    g5 = ["age"] + [f"is_{m}" for m in models]

    # ---- Etiket: sonraki 24 saatte arıza var mı? (geleceğe bakar — sadece etiket için) ----
    f_hour = (fail.groupBy("machineID", "datetime").agg(F.lit(1).alias("fail_now"),
                                                       F.concat_ws("|", F.sort_array(F.collect_set("failure"))).alias("fail_comps")))
    df = df.join(f_hour, ["machineID", "datetime"], "left").fillna({"fail_now": 0})
    w_future = w_order.rangeBetween(1, horizon * HOUR)
    df = df.withColumn("failure_24h", F.coalesce(F.max("fail_now").over(w_future), F.lit(0)).cast("int"))
    # Çok sınıflı (opsiyonel): sonraki 24 saatteki ilk arızanın bileşeni
    df = df.withColumn("next_fail_comp", F.coalesce(F.first("fail_comps", ignorenulls=True).over(w_future), F.lit("none")))
    df = df.drop("fail_now", "fail_comps")

    FEATURE_GROUPS.update({"G1": list(sensors), "G2": g2, "G3": g3, "G4": g4, "G5": g5})
    return df


def main(sizes):
    ensure_dirs()
    cfg = load_config()
    spark = get_spark("features")
    for size in sizes:
        df = build_features(spark, size, cfg)
        n_rows = spark.read.parquet(str(SCALED / size / "parquet" / "telemetry")).count()
        # B4: özellik üretim süresi — noop yazma tüm planı çalıştırır ama diske yazmaz
        med, mn, mx, mem, _ = measure(lambda: df.write.format("noop").mode("overwrite").save(), spark=spark)
        log_result({"deney": "B4_ozellik_uretimi", "boyut": size, "satir_sayisi": n_rows, "format": "parquet",
                    "motor": "spark", "islem": "window+join+label (noop)", "tekrar": 3,
                    "sure_sn": round(med, 3), "sure_min": round(mn, 3), "sure_max": round(mx, 3),
                    "bellek_mb": round(mem, 1)}, spark=spark)
        df.write.mode("overwrite").parquet(str(GOLD / size))
        gold = spark.read.parquet(str(GOLD / size))
        n, pos = gold.count(), gold.filter("failure_24h = 1").count()
        print(f"gold/{size}: satır={n:,} (telemetri={n_rows:,})  pozitif={pos:,} ({pos / n:.4%})  "
              f"sütun={len(gold.columns)}  B4 medyan={med:.1f}s")
    print({k: len(v) for k, v in FEATURE_GROUPS.items()})
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:] or list(load_config()["sizes"].keys()))
