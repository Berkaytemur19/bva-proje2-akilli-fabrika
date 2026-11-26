"""Öğrenci 2 — Kalite ölçümü (sadece raporlar, veriyi değiştirmez). Tamamı Spark yerleşik fonksiyonlarıyla.

  eksik hücre · tekrar eden (machineID, datetime) · aralık dışı · robust-z uç değer ·
  donmuş sensör satırı · beklenen saatlik ızgarada eksik saat · gürültülü makine
"""
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def robust_stats(df, sensors):
    """Makine bazında medyan ve MAD (median absolute deviation) — uç değerlerden etkilenmez."""
    med = df.groupBy("machineID").agg(*[F.percentile_approx(s, 0.5, 10000).alias(f"{s}_med") for s in sensors])
    j = df.join(F.broadcast(med), "machineID")
    mad = j.groupBy("machineID").agg(*[F.percentile_approx(F.abs(F.col(s) - F.col(f"{s}_med")), 0.5, 10000)
                                       .alias(f"{s}_mad") for s in sensors])
    return med.join(mad, "machineID")


def add_flags(df, cfg):
    """Her satıra sensör bazında kalite bayrakları ekler (rng_*, spk_*, stk_*)."""
    q, sensors = cfg["quality"], cfg["dataset"]["sensors"]
    st = robust_stats(df, sensors)
    df = df.join(F.broadcast(st), "machineID")
    w = Window.partitionBy("machineID").orderBy("datetime")
    k = q["stuck_window_hours"] - 1
    for s in sensors:
        lo, hi = q["bounds"][s]
        df = df.withColumn(f"rng_{s}", F.col(s).isNotNull() & ((F.col(s) < lo) | (F.col(s) > hi)))
        rz = F.abs(F.col(s) - F.col(f"{s}_med")) / (1.4826 * F.col(f"{s}_mad"))
        df = df.withColumn(f"spk_{s}", F.col(s).isNotNull() & ~F.col(f"rng_{s}") & (rz > q["robust_z_threshold"]))
        back = F.stddev(s).over(w.rowsBetween(-k, 0))
        fwd = F.stddev(s).over(w.rowsBetween(0, k))
        cnt_b = F.count(s).over(w.rowsBetween(-k, 0))
        cnt_f = F.count(s).over(w.rowsBetween(0, k))
        df = df.withColumn(f"stk_{s}", ((back == 0) & (cnt_b == k + 1)) | ((fwd == 0) & (cnt_f == k + 1)))
    return df.drop(*[c for s in sensors for c in (f"{s}_med", f"{s}_mad")])


def noisy_machines(df, cfg):
    """Gürültü satır bazında görünmez; makine bazında 1 saatlik farkın robust std'si ile tespit edilir."""
    q, s = cfg["quality"], cfg["inject"]["noise_sensor"]
    w = Window.partitionBy("machineID").orderBy("datetime")
    d = df.withColumn("d", F.col(s) - F.lag(s).over(w))
    per = d.groupBy("machineID").agg((F.percentile_approx("d", 0.75, 10000) - F.percentile_approx("d", 0.25, 10000))
                                     .alias("iqr")).withColumn("rstd", F.col("iqr") / 1.349)
    med = per.agg(F.percentile_approx("rstd", 0.5)).first()[0]
    return sorted(r.machineID for r in per.filter(F.col("rstd") > q["noisy_machine_ratio"] * med).collect())


def report(df, cfg, name):
    """Kalite metrikleri sözlüğü (önce/sonra karşılaştırması için)."""
    sensors = cfg["dataset"]["sensors"]
    f = add_flags(df, cfg).cache()
    agg = f.agg(F.count("*").alias("satir"),
                *[F.sum(F.col(s).isNull().cast("int")).alias(f"null_{s}") for s in sensors],
                *[F.sum(F.col(f"rng_{s}").cast("int")).alias(f"aralik_disi_{s}") for s in sensors],
                *[F.sum(F.col(f"spk_{s}").cast("int")).alias(f"robust_z_uc_{s}") for s in sensors],
                F.sum(F.greatest(*[F.col(f"stk_{s}").cast("int") for s in sensors])).alias("donmus_satir"),
                F.min("datetime").alias("tmin"), F.max("datetime").alias("tmax")).first().asDict()
    n_keys = df.select("machineID", "datetime").distinct().count()
    n_m = df.select("machineID").distinct().count()
    expected = n_m * (int((agg["tmax"] - agg["tmin"]).total_seconds() // 3600) + 1)
    f.unpersist()
    out = {"veri": name, "satir": agg["satir"], "tekrar_eden_satir": agg["satir"] - n_keys,
           "eksik_saat": expected - n_keys, "donmus_satir": agg["donmus_satir"],
           "eksik_hucre": sum(agg[f"null_{s}"] for s in sensors),
           "aralik_disi": sum(agg[f"aralik_disi_{s}"] for s in sensors),
           "robust_z_uc_deger": sum(agg[f"robust_z_uc_{s}"] for s in sensors),
           "gurultulu_makine": noisy_machines(df, cfg)}
    return out
