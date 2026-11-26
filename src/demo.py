"""Sunum demosu — iki parça, toplam ~1,5 dakika.

 1) MODEL (Öğrenci 4, prescriptive): test dönemindeki gerçek bir arızadan önceki 48 saatte eğitilmiş
    Random Forest'ın verdiği risk skoru saat saat yazdırılır. Eşik aşıldığında "ALARM" görülür →
    "arızadan kaç saat önce uyarı verdik?" sorusunun canlı cevabı.
 2) STREAMING (Öğrenci 5): sensör simülatörü saniyede N olay gönderir, Spark Structured Streaming her
    mikro-batch'i işler; ekrana canlı olarak olay sayısı, alarm sayısı ve uçtan uca gecikme basılır.

Ön koşul: gold/M, data/models/rf_M ve scaled/M hazır olmalı (README §6'daki adımlar).

Çalıştır:  python -m src.demo                 # ikisi birden (model + 30 sn streaming, 1000 olay/sn)
           python -m src.demo model           # sadece model parçası
           python -m src.demo stream 30 1000  # sadece streaming (süre sn, olay/sn)
Çıktı   :  reports/results/demo_ariza_oncesi_risk.csv (model parçasının sayıları)
"""
import json
import warnings
import shutil
import sys
import time

import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.common.paths import CHECKPOINTS, DATA, GOLD, RAW, RESULTS, STREAM_IN, load_config
from src.common.spark_session import get_spark

BAR = 40
warnings.filterwarnings("ignore", category=DeprecationWarning)  # demo ekranı temiz kalsın


def baslik(metin):
    print("\n" + "=" * 72 + f"\n  {metin}\n" + "=" * 72, flush=True)


def demo_model(spark, cfg):
    baslik("DEMO 1 — Model: gerçek bir arızadan önceki 48 saatte risk skoru")
    meta = json.load(open(DATA / "models" / "rf_M_meta.json", encoding="utf-8"))
    esik, cols = meta["esik"], meta["ozellikler"]
    model = PipelineModel.load(str(DATA / "models" / "rf_M"))

    failures = pd.read_csv(RAW / "PdM_failures.csv", parse_dates=["datetime"])
    test_f = failures[failures.datetime >= pd.Timestamp(cfg["split"]["test_start"]) + pd.Timedelta(hours=48)]
    olay = test_f.sort_values(["datetime", "machineID"]).iloc[0]   # test dönemindeki ilk arıza (deterministik)
    t_f, mid, comp = olay.datetime, int(olay.machineID), olay.failure
    print(f"Seçilen olay: makine {mid}, bileşen {comp}, arıza zamanı {t_f}  ·  karar eşiği {esik}")

    gold = spark.read.parquet(str(GOLD / "M")).fillna(0, subset=cols)
    rows = gold.filter((F.col("machineID") == mid)
                       & (F.col("datetime") >= str(t_f - pd.Timedelta(hours=48)))
                       & (F.col("datetime") < str(t_f)))
    pred = model.transform(rows)
    pdf = (pred.select("datetime", "failure_24h", vector_to_array("probability")[1].alias("risk"))
           .orderBy("datetime").toPandas())
    pdf["saat_kala"] = ((t_f - pdf.datetime).dt.total_seconds() // 3600).astype(int)
    pdf["alarm"] = pdf.risk >= esik
    ilk = int(pdf[pdf.alarm].saat_kala.max()) if pdf.alarm.any() else None  # ilk alarm: arızadan kaç saat önce

    print(f"\n{'zaman':<17} {'kalan':>6}  {'risk':>5}  {'':<{BAR}}  durum")
    for r in pdf.itertuples():
        if r.saat_kala % 3 and r.saat_kala != ilk:
            continue  # ekranda her 3 saatte bir satır + ilk alarm satırı
        bar = "#" * int(round(r.risk * BAR))
        durum = "ALARM" if r.alarm else "normal"
        print(f"{r.datetime:%Y-%m-%d %H:%M} {r.saat_kala:>5}s  {r.risk:5.2f}  {bar:<{BAR}}  {durum}", flush=True)
        time.sleep(0.15)

    print(f"\nSonuç: model bu arıza için ilk alarmı arızadan {ilk} saat önce verdi."
          if ilk is not None else "\nSonuç: bu olayda eşik aşılmadı.")
    pdf.assign(machineID=mid, bilesen=comp, ariza_zamani=t_f, esik=esik).to_csv(
        RESULTS / "demo_ariza_oncesi_risk.csv", index=False)


def demo_stream(spark, cfg, seconds=30, rate=1000):
    from src.ogrenci5_mimari.streaming.sensor_simulator import Simulator, load_events
    from src.ogrenci5_mimari.streaming.stream_job import start_queries

    baslik(f"DEMO 2 — Streaming: {seconds} sn boyunca saniyede {rate:,} sensör olayı".replace(",", "."))
    in_dir, out_dir, ck = STREAM_IN / "demo", DATA / "stream_out" / "demo", CHECKPOINTS / "demo"
    for p in (in_dir, out_dir, ck):
        shutil.rmtree(p, ignore_errors=True)
    in_dir.mkdir(parents=True)
    stats = []
    q1, q2 = start_queries(spark, cfg, in_dir, out_dir, ck, stats)
    time.sleep(3)
    sim = Simulator(rate, seconds, in_dir, load_events())
    sim.start()
    print(f"{'mikro-batch':>11} {'olay':>7} {'alarm':>6} {'gecikme p50':>12}", flush=True)
    shown, deadline = 0, None
    while True:
        while shown < len(stats):
            s = stats[shown]; shown += 1
            print(f"{s['batch_id']:>11} {s['n']:>7} {s['alarms']:>6} {s['latency_p50']:>10.2f} sn", flush=True)
        if not sim.is_alive():
            deadline = deadline or time.time() + 30
            if sum(s["n"] for s in stats) >= sim.sent or time.time() > deadline:
                break
        time.sleep(0.3)
    time.sleep(1)
    n_win = spark.sql("SELECT count(*) AS c FROM pencere_ozetleri").first()["c"]
    q1.stop(); q2.stop()
    spark.catalog.dropTempView("pencere_ozetleri")

    toplam, alarm = sum(s["n"] for s in stats), sum(s["alarms"] for s in stats)
    print(f"\nGönderilen {sim.sent:,} · işlenen {toplam:,} · alarm {alarm:,} · pencere özeti {n_win:,} satır".replace(",", "."))
    alarms_path = out_dir / "alarms"
    if alarm and alarms_path.exists():
        top = (spark.read.parquet(str(alarms_path)).groupBy("machineID").count()
               .orderBy(F.desc("count"), "machineID").limit(5).toPandas())
        print("En çok alarm veren makineler:", ", ".join(f"makine {int(r.machineID)} ({int(r['count'])})"
                                                        for _, r in top.iterrows()))


def main(args):
    cfg = load_config()
    spark = get_spark("demo", **{"spark.sql.shuffle.partitions": 4})
    part = args[0] if args else "hepsi"
    if part in ("hepsi", "model"):
        demo_model(spark, cfg)
    if part in ("hepsi", "stream"):
        sec = int(args[1]) if len(args) > 1 else 30
        rate = int(args[2]) if len(args) > 2 else 1000
        demo_stream(spark, cfg, sec, rate)
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
