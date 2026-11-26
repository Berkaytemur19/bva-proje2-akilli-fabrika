"""Öğrenci 3 — Benchmark grafikleri (Grafik 05, 06). Tüm sayılar reports/results/*.csv'den okunur.

Çalıştır:  python -m src.ogrenci3_spark_aggregation.plots
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.paths import FIGURES, RESULTS
from src.ogrenci1_veri_hazirlama.eda import INK2, SERIES, SURFACE  # aynı stil (rcParams da yüklenir)

SIZES = ["S", "M", "L"]


def latest(bench: pd.DataFrame, keys) -> pd.DataFrame:
    """Aynı ölçüm birden çok kez çalıştırıldıysa en sonuncuyu al."""
    return bench.sort_values("tarih").groupby(keys, as_index=False).last()


def grouped_bars(ax, data: pd.DataFrame, col: str, fmt: str, labels: dict):
    x = np.arange(len(SIZES))
    width = 0.36
    for i, (key, label) in enumerate(labels.items()):
        vals = [data.loc[(data.boyut == s) & (data.key == key), col].squeeze() for s in SIZES]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=label, color=SERIES[i], edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt=fmt, fontsize=7.5, color=INK2, padding=2)
    ax.set_xticks(x, [f"{s}" for s in SIZES])
    ax.grid(axis="x", visible=False)


def fig_formats(bench, sizes_df):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    tel = sizes_df[sizes_df.tablo == "telemetry"].copy()
    disk = pd.concat([tel.assign(key="csv", mb=tel.csv_mb), tel.assign(key="parquet", mb=tel.parquet_mb)])
    labels = {"csv": "CSV", "parquet": "Parquet"}
    grouped_bars(axes[0], disk, "mb", "%.1f", labels)
    axes[0].set_title("Disk boyutu (MB)", loc="left")
    titles = {"B1_okuma_aggregation": "B1 Okuma + makine×gün agg (sn)",
              "B2a_column_pruning": "B2a Tek sütun okuma (sn)",
              "B2b_predicate_pushdown": "B2b machineID=7 filtresi (sn)"}
    for ax, (deney, title) in zip(axes[1:], titles.items()):
        d = latest(bench[bench.deney == deney], ["boyut", "format"]).assign(key=lambda x: x.format)
        grouped_bars(ax, d, "sure_sn", "%.2f", labels)
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("CSV vs Parquet — Spark, S=105K · M=876K · L=5,26M satır (1 ısınma + 3 ölçüm, medyan)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "05_csv_vs_parquet.png")
    plt.close(fig)


def fig_engines(bench):
    d = latest(bench[bench.deney == "B3_motor"], ["boyut", "motor"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title, fmt in ((axes[0], "sure_sn", "Süre (sn, log ölçek)", "{:.2f}"),
                                (axes[1], "bellek_mb", "Tepe bellek (MB)", "{:.0f}")):
        for i, (motor, label) in enumerate((("pandas", "Pandas (tek çekirdek)"), ("spark", "Spark local[*] (20 thread)"))):
            m = d[d.motor == motor].set_index("boyut").loc[SIZES]
            ax.plot(m.satir_sayisi, m[col], marker="o", markersize=7, linewidth=2, color=SERIES[i], label=label)
            for xv, yv in zip(m.satir_sayisi, m[col]):
                ax.annotate(fmt.format(yv), (xv, yv), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=7.5, color=INK2)
        ax.set_xscale("log")
        if col == "sure_sn":
            ax.set_yscale("log")
        ax.set_xlabel("telemetri satır sayısı (log)")
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("B3 Pandas vs Spark — Parquet oku + makine×gün aggregation", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "06_pandas_vs_spark.png")
    plt.close(fig)


def main():
    global SIZES
    bench = pd.read_csv(RESULTS / "benchmarks.csv")
    sizes_df = pd.read_csv(RESULTS / "olcekleme_boyutlari.csv")
    SIZES = [s for s in ("S", "M", "L") if s in set(bench.boyut) and s in set(sizes_df.boyut)]  # eldeki boyutlar
    fig_formats(bench, sizes_df)
    fig_engines(bench)
    print("Grafik 05 ve 06 yazıldı.")


if __name__ == "__main__":
    main()
