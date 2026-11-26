"""Öğrenci 2 — Temizleme pipeline'ı (Bronze → Silver), tamamı Spark, her boyuta uygulanabilir.

 1) tekrar eden (machineID, datetime) → dropDuplicates
 2) aralık dışı (fiziksel imkânsız) → null           [kural tabanlı]
 3) robust z > eşik (ani sıçrama)   → null           [makine bazında medyan/MAD]
 4) donmuş sensör (6s std = 0)      → null
 5) eksik saatler → beklenen saatlik ızgara ile eklenir
 6) null'lar → makine içinde ileri doldurma (yoksa geri doldurma); uzun boşluklar işaretlenir
 7) gürültülü makineler → titreşim, geçmiş 3 saatlik ortalama ile yumuşatılır (gelecek kullanılmaz)

Çalıştır:  python -m src.ogrenci2_veri_kalitesi.clean_pipeline [boyut=M]
  - orijinal veriye ve kirli (enjekte) veriye uygulanır, önce/sonra raporu + tespit oranları yazılır.
Çıktı   :  data/silver/<boyut>/telemetry · data/silver/<boyut>_clean/telemetry ·
           reports/results/kalite_raporu.json · reports/figures/09_veri_kalitesi.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.common.paths import FIGURES, RESULTS, SCALED, SILVER, load_config
from src.common.spark_session import get_spark
from src.ogrenci2_veri_kalitesi.quality_checks import add_flags, noisy_machines, report


def clean(spark, df, cfg):
    q, sensors = cfg["quality"], cfg["dataset"]["sensors"]
    keep_truth = "inj_type" in df.columns
    n0 = df.count()
    df = df.dropDuplicates(["machineID", "datetime"])
    n_dup = n0 - df.count()
    noisy = noisy_machines(df, cfg)

    df = add_flags(df, cfg)
    for s in sensors:
        df = df.withColumn(f"null0_{s}", F.col(s).isNull())
        df = df.withColumn(s, F.when(F.col(f"rng_{s}") | F.col(f"spk_{s}") | F.col(f"stk_{s}"), None).otherwise(F.col(s)))
    df = (df.withColumn("flag_outlier", F.greatest(*[(F.col(f"rng_{s}") | F.col(f"spk_{s}")).cast("int") for s in sensors]))
            .withColumn("flag_stuck", F.greatest(*[F.col(f"stk_{s}").cast("int") for s in sensors]))
            .withColumn("flag_null", F.greatest(*[F.col(f"null0_{s}").cast("int") for s in sensors])))

    # 5) beklenen saatlik ızgara
    rng = df.groupBy("machineID").agg(F.min("datetime").alias("a"), F.max("datetime").alias("b"))
    grid = rng.select("machineID", F.explode(F.sequence("a", "b", F.expr("INTERVAL 1 HOUR"))).alias("datetime"))
    df = grid.join(df, ["machineID", "datetime"], "left").withColumn("flag_gap", F.col("flag_null").isNull().cast("int"))
    df = df.fillna({"flag_outlier": 0, "flag_stuck": 0, "flag_null": 0})

    # 6) ileri / geri doldurma
    w = Window.partitionBy("machineID").orderBy("datetime")
    w_ff = w.rowsBetween(Window.unboundedPreceding, 0)
    w_bf = w.rowsBetween(0, Window.unboundedFollowing)
    df = df.withColumn("imputed", F.greatest(*[F.col(s).isNull().cast("int") for s in sensors]))
    for s in sensors:
        df = df.withColumn(s, F.coalesce(F.col(s), F.last(s, ignorenulls=True).over(w_ff),
                                         F.first(s, ignorenulls=True).over(w_bf)))
    # uzun boşluk: art arda imputed sayısı
    grp = F.sum((F.col("imputed") == 0).cast("int")).over(w_ff)
    df = df.withColumn("_g", grp)
    df = df.withColumn("_run", F.sum("imputed").over(Window.partitionBy("machineID", "_g")))
    df = df.withColumn("flag_long_gap", ((F.col("imputed") == 1) & (F.col("_run") >= q["long_gap_hours"])).cast("int"))

    # 7) gürültülü makinelerde yumuşatma (sadece geçmiş)
    s = cfg["inject"]["noise_sensor"]
    df = df.withColumn(s, F.when(F.col("machineID").isin(noisy), F.avg(s).over(w.rowsBetween(-2, 0))).otherwise(F.col(s)))

    cols = ["datetime", "machineID", *sensors, "imputed", "flag_outlier", "flag_stuck", "flag_null", "flag_gap", "flag_long_gap"]
    if keep_truth:
        cols.append("inj_type")
    return df.select(*cols), {"silinen_tekrar": n_dup, "gurultulu_makine": noisy}


def detection(cleaned, info, inj_summary):
    """Enjekte edilen hata ↔ pipeline tespiti (precision / recall)."""
    c = cleaned.cache()

    def pr(flag, types):
        tp = c.filter((F.col(flag) == 1) & F.col("inj_type").isin(types)).count()
        fp = c.filter((F.col(flag) == 1) & (F.col("inj_type").isNull() | ~F.col("inj_type").isin(types))).count()
        tot = c.filter(F.col("inj_type").isin(types)).count()
        return {"enjekte": tot, "tespit_dogru": tp, "yanlis_alarm": fp,
                "recall": round(tp / tot, 4) if tot else None, "precision": round(tp / (tp + fp), 4) if tp + fp else None}

    res = {"uc_deger (spike+impossible)": pr("flag_outlier", ["spike", "impossible"]),
           "donmus_sensor": pr("flag_stuck", ["stuck"]),
           "eksik_hucre": pr("flag_null", ["null"])}
    inj_dup = inj_summary["inj_type_sayilari"].get("duplicate", 0)
    res["tekrar_eden"] = {"enjekte": inj_dup, "silinen": info["silinen_tekrar"]}
    res["eksik_saat"] = {"enjekte": inj_summary["gap"]["silinen_satir"], "eklenen": c.filter("flag_gap = 1").count()}
    truth_noise = set(inj_summary["noise"]["makine"])
    found = set(info["gurultulu_makine"])
    res["gurultulu_makine"] = {"enjekte": sorted(truth_noise), "tespit": sorted(found),
                               "recall": round(len(found & truth_noise) / len(truth_noise), 4),
                               "precision": round(len(found & truth_noise) / len(found), 4) if found else None}
    c.unpersist()
    return res


def main(size="M"):
    cfg = load_config()
    spark = get_spark("clean")
    inj_summary = json.loads((RESULTS / "enjeksiyon_ozeti.json").read_text(encoding="utf-8"))
    orig = spark.read.parquet(str(SCALED / size / "parquet" / "telemetry"))
    dirty = spark.read.parquet(str(SILVER / f"{size}_dirty" / "telemetry"))

    rep = {"once": [report(orig, cfg, "orijinal"), report(dirty.drop("inj_type"), cfg, "kirli (enjekte)")]}
    clean_orig, info_o = clean(spark, orig, cfg)
    clean_orig.write.mode("overwrite").parquet(str(SILVER / size / "telemetry"))
    clean_dirty, info_d = clean(spark, dirty, cfg)
    clean_dirty.write.mode("overwrite").parquet(str(SILVER / f"{size}_clean" / "telemetry"))
    co = spark.read.parquet(str(SILVER / size / "telemetry"))
    cd = spark.read.parquet(str(SILVER / f"{size}_clean" / "telemetry"))
    sensors = cfg["dataset"]["sensors"]
    rep["sonra"] = [report(co.select("datetime", "machineID", *sensors), cfg, "orijinal → temiz"),
                    report(cd.select("datetime", "machineID", *sensors), cfg, "kirli → temiz")]
    rep["orijinalde_yanlis_alarm"] = {k: co.filter(f"{k} = 1").count() for k in ("flag_outlier", "flag_stuck", "flag_gap")}
    rep["orijinalde_yanlis_alarm"]["gurultulu_makine"] = info_o["gurultulu_makine"]
    rep["tespit"] = detection(cd, info_d, inj_summary)
    (RESULTS / "kalite_raporu.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    plot(spark, rep, dirty, cd, inj_summary, sensors)
    spark.stop()


def plot(spark, rep, dirty, cd, inj, sensors):
    from src.ogrenci1_veri_hazirlama.eda import CRITICAL, INK2, SERIES, SURFACE
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    t = rep["tespit"]
    names = ["uc_deger (spike+impossible)", "donmus_sensor", "eksik_hucre"]
    labels = ["Uç değer", "Donmuş sensör", "Eksik hücre", "Tekrar eden", "Eksik saat"]
    inj_v = [t[n]["enjekte"] for n in names] + [t["tekrar_eden"]["enjekte"], t["eksik_saat"]["enjekte"]]
    det_v = [t[n]["tespit_dogru"] for n in names] + [t["tekrar_eden"]["silinen"], t["eksik_saat"]["eklenen"]]
    x = range(len(labels))
    b1 = ax.bar([i - 0.2 for i in x], inj_v, 0.4, color=SERIES[0], label="enjekte edilen", edgecolor=SURFACE, linewidth=2)
    b2 = ax.bar([i + 0.2 for i in x], det_v, 0.4, color=SERIES[1], label="yakalanan/düzeltilen", edgecolor=SURFACE, linewidth=2)
    ax.bar_label(b1, fontsize=7, color=INK2, padding=2); ax.bar_label(b2, fontsize=7, color=INK2, padding=2)
    ax.set_xticks(list(x), labels, fontsize=8); ax.set_yscale("log"); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8); ax.set_title("Enjekte edilen vs yakalanan hata (log ölçek)", loc="left")
    # örnek seri: donmuş sensör olan makine
    m = inj["stuck"]["makine"][0]
    s = "pressure"
    dp = dirty.filter(F.col("machineID") == m).select("datetime", s, "inj_type").toPandas().sort_values("datetime")
    stuck_t = dp[dp.inj_type == "stuck"].datetime
    t0, t1 = stuck_t.min() - pd.Timedelta(days=3), stuck_t.max() + pd.Timedelta(days=3)
    dp = dp[(dp.datetime >= t0) & (dp.datetime <= t1)]
    cp = cd.filter(F.col("machineID") == m).select("datetime", s).toPandas().sort_values("datetime")
    cp = cp[(cp.datetime >= t0) & (cp.datetime <= t1)]
    ax = axes[1]
    ax.plot(dp.datetime, dp[s], color=SERIES[0], linewidth=1.2, label="kirli")
    ax.plot(cp.datetime, cp[s], color=SERIES[1], linewidth=1.2, label="temizlenmiş")
    bad = dp[dp.inj_type.isin(["spike", "impossible", "null"])]
    ax.scatter(bad.datetime, bad[s].fillna(dp[s].median()), color=CRITICAL, s=18, zorder=5, label="enjekte hata noktası")
    ax.axvspan(stuck_t.min(), stuck_t.max(), color=CRITICAL, alpha=0.08, linewidth=0)
    ax.text(stuck_t.min(), ax.get_ylim()[1] * 0.97, " donmuş sensör (24s)", fontsize=7.5, color=INK2, va="top")
    ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.set_title(f"Makine {m}, basınç: önce / sonra", loc="left")
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(FIGURES / "09_veri_kalitesi.png")
    plt.close(fig)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["M"]))
