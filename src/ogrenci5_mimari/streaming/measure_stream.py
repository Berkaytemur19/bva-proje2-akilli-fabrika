"""Öğrenci 5b — Streaming ölçümü: farklı olay hızlarında throughput ve uçtan uca gecikme (B6).

Her hız (config: 100 / 1.000 / 10.000 olay/sn) için: temiz klasör → stream işi başlat → simülatör
`run_seconds` boyunca yazar → kuyruk boşalana kadar bekle → durdur → metrikler.

Çalıştır:  python -m src.ogrenci5_mimari.streaming.measure_stream
Çıktı   :  reports/results/streaming.csv · reports/figures/10_streaming.png
"""
import shutil
import statistics
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.paths import CHECKPOINTS, DATA, FIGURES, RESULTS, STREAM_IN, load_config
from src.common.spark_session import get_spark
from src.common.timing import hardware_info
from src.ogrenci5_mimari.streaming.sensor_simulator import Simulator, load_events
from src.ogrenci5_mimari.streaming.stream_job import start_queries


def run_rate(spark, cfg, rate, seconds, events):
    in_dir, out_dir, ck = STREAM_IN / f"r{rate}", DATA / "stream_out" / f"r{rate}", CHECKPOINTS / f"r{rate}"
    for p in (in_dir, out_dir, ck):
        shutil.rmtree(p, ignore_errors=True)
    in_dir.mkdir(parents=True)
    stats = []
    q1, q2 = start_queries(spark, cfg, in_dir, out_dir, ck, stats)
    time.sleep(3)  # sorgular hazır olsun
    sim = Simulator(rate, seconds, in_dir, events)
    sim.start(); sim.join()
    deadline = time.time() + 60
    while sum(s["n"] for s in stats) < sim.sent and time.time() < deadline:
        time.sleep(0.5)
    time.sleep(2)
    prog = [p for p in q1.recentProgress if p["numInputRows"] > 0]
    win_prog = q2.lastProgress or {}
    state_rows = sum(op.get("numRowsTotal", 0) for op in win_prog.get("stateOperators", []))
    n_windows = spark.sql("SELECT count(*) AS c FROM pencere_ozetleri").first()["c"]
    q1.stop(); q2.stop()
    spark.catalog.dropTempView("pencere_ozetleri")

    processed = sum(s["n"] for s in stats)
    span = stats[-1]["t_end"] - stats[0]["t_start"] if stats else float("nan")
    p50 = [s["latency_p50"] for s in stats]; p95 = [s["latency_p95"] for s in stats]
    durs = [s["t_end"] - s["t_start"] for s in stats]
    row = {"olay_hizi_hedef": rate, "sure_sn": seconds, "gonderilen": sim.sent, "islenen": processed,
           "alarm": sum(s["alarms"] for s in stats), "mikro_batch": len(stats),
           "throughput_olay_sn": round(processed / span, 1) if span else None,
           "spark_processedRowsPerSecond_ort": round(float(np.mean([p["processedRowsPerSecond"] for p in prog])), 1) if prog else None,
           "gecikme_p50_sn_medyan": round(statistics.median(p50), 3) if p50 else None,
           "gecikme_p95_sn_medyan": round(statistics.median(p95), 3) if p95 else None,
           "gecikme_p95_sn_max": round(max(p95), 3) if p95 else None,
           "batch_suresi_sn_medyan": round(statistics.median(durs), 3) if durs else None,
           "pencere_state_satir": state_rows, "pencere_ozet_satir": n_windows}
    print(row, flush=True)
    return row


def plot(df):
    from src.ogrenci1_veri_hazirlama.eda import INK2, SERIES
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = df.olay_hizi_hedef
    ax = axes[0]
    ax.plot(x, x, linestyle=":", color=INK2, linewidth=1, label="hedef (gönderim hızı)")
    ax.plot(x, df.throughput_olay_sn, marker="o", markersize=8, linewidth=2, color=SERIES[0], label="ölçülen throughput")
    for xv, yv in zip(x, df.throughput_olay_sn):
        ax.annotate(f"{yv:,.0f}", (xv, yv), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("olay/sn (log)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Throughput (işlenen olay/sn)", loc="left")
    ax = axes[1]
    ax.plot(x, df.gecikme_p50_sn_medyan, marker="o", markersize=8, linewidth=2, color=SERIES[0], label="p50 gecikme")
    ax.plot(x, df.gecikme_p95_sn_medyan, marker="o", markersize=8, linewidth=2, color=SERIES[1], label="p95 gecikme")
    for col in ("gecikme_p50_sn_medyan", "gecikme_p95_sn_medyan"):
        for xv, yv in zip(x, df[col]):
            ax.annotate(f"{yv:.2f}", (xv, yv), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=INK2)
    ax.set_xscale("log"); ax.set_ylim(0, max(df.gecikme_p95_sn_medyan) * 1.25); ax.set_xlabel("olay/sn (log)"); ax.set_ylabel("saniye"); ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Uçtan uca gecikme (gönderim → alarm yazıldı)", loc="left")
    fig.suptitle("B6 Structured Streaming — dosya kaynağı, 1 sn tetik, local[*]", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "10_streaming.png")
    plt.close(fig)


def main(rates=None):
    cfg = load_config()
    rates = rates or cfg["streaming"]["rates_per_sec"]
    seconds = cfg["streaming"]["run_seconds"]
    spark = get_spark("streaming", **{"spark.sql.shuffle.partitions": 4})
    events = load_events()
    hw = hardware_info(spark)
    rows = [{**run_rate(spark, cfg, r, seconds, events), **hw} for r in rates]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "streaming.csv", index=False)
    plot(df)
    spark.stop()


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or None)
