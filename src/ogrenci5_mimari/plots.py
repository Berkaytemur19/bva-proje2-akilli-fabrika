"""Öğrenci 5 — Batch aşama süreleri grafiği (Grafik 11). Sayılar reports/results/benchmarks.csv'den.

Çalıştır:  python -m src.ogrenci5_mimari.plots
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.common.paths import FIGURES, RESULTS
from src.ogrenci1_veri_hazirlama.eda import INK2, SERIES, SURFACE

STAGES = ["bronze", "silver", "gold", "skor", "rapor"]
SIZES = ["S", "M", "L"]


def main():
    b = pd.read_csv(RESULTS / "benchmarks.csv")
    b = b[b.deney == "B7_batch"].sort_values("tarih").groupby(["boyut", "islem"], as_index=False).last()
    global SIZES
    SIZES = [s for s in ("S", "M", "L") if s in set(b.boyut)]  # eldeki boyutlar
    rows = b[b.islem != "toplam"].pivot(index="boyut", columns="islem", values="sure_sn").loc[SIZES, STAGES]
    tot = b[b.islem == "toplam"].set_index("boyut").loc[SIZES]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    left = pd.Series(0.0, index=SIZES)
    colors = SERIES + ["#e87ba4"]
    for i, st in enumerate(STAGES):
        ax.barh(SIZES, rows[st], left=left, color=colors[i], edgecolor=SURFACE, linewidth=2, label=st, height=0.55)
        left += rows[st]
    for s in SIZES:
        ax.text(left[s] + 4, s, f"{tot.loc[s, 'sure_sn']:.0f} sn", va="center", fontsize=8.5, color=INK2)
    ax.invert_yaxis(); ax.set_xlabel("saniye"); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=1, loc="upper right")
    ax.set_title("Uçtan uca batch: aşama süreleri (tek çalıştırma)", loc="left")
    ax = axes[1]
    thr = tot.satir_sayisi / tot.sure_sn
    bars = ax.bar(SIZES, thr, color=SERIES[0], edgecolor=SURFACE, linewidth=2, width=0.55)
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in thr], fontsize=8, color=INK2, padding=2)
    ax.set_ylabel("satır/sn"); ax.grid(axis="x", visible=False)
    ax.set_title("Batch throughput (telemetri satırı / toplam süre)", loc="left")
    fig.suptitle("B7 Batch mimarisi — S=105K · M=876K · L=5,26M satır", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "11_batch_asamalari.png")
    plt.close(fig)
    print("Grafik 11 yazıldı.")


if __name__ == "__main__":
    main()
