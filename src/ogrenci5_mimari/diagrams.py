"""Öğrenci 5 — Mimari şemaları PNG olarak çizer (kaynak: reports/mimari/*.mmd ile aynı içerik).

Çalıştır:  python -m src.ogrenci5_mimari.diagrams
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.common.paths import MIMARI

INK, INK2, LINE = "#0b0b0b", "#52514e", "#8a8984"
FILL = {"src": "#eef4fc", "spark": "#fdeee7", "out": "#e8f7f1", "static": "#f4f3f0"}


def box(ax, x, y, w, h, text, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=FILL[kind], edgecolor=LINE, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.35)


def arrow(ax, p, q, label=None, dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=INK2, linewidth=1.3,
                                 linestyle="--" if dashed else "-", shrinkA=2, shrinkB=2))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, label, ha="center", fontsize=7, color=INK2)


def batch():
    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 3); ax.axis("off")
    ax.add_patch(FancyBboxPatch((1.95, 0.35), 8.6, 2.2, boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor="none", edgecolor=LINE, linewidth=1, linestyle=":"))
    ax.text(2.05, 2.42, "Apache Spark (local[*]) — her aşama Parquet olarak diske yazar", fontsize=7.5, color=INK2)
    steps = [("Ham CSV\nPdM_*.csv", "src"), ("BRONZE\nParquet (ham)\nÖ1", "spark"),
             ("SILVER\ntemiz telemetri\nÖ2 kalite", "spark"), ("GOLD\n58 özellik + etiket\nÖ3 window/join", "spark"),
             ("MODEL\nMLlib Random Forest\nÖ4", "spark"), ("SKOR + RAPOR\nen riskli makineler", "out")]
    w, h, gap = 1.75, 1.3, 0.37
    for i, (t, k) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, 0.75, w, h, t, k)
        if i:
            arrow(ax, (x - gap, 1.4), (x, 1.4))
    ax.set_title("Batch mimarisi (Öğrenci 5a) — medallion: bronze → silver → gold", loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(MIMARI / "batch_mimari.png", dpi=130); plt.close(fig)


def streaming():
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis("off")
    box(ax, 0.1, 1.8, 2.0, 1.1, "Sensör simülatörü\n100 / 1.000 / 10.000\nolay/sn", "src")
    box(ax, 2.7, 1.8, 1.7, 1.1, "data/stream_in/\nJSON-lines\n(atomik yazım)", "src")
    box(ax, 5.0, 1.8, 2.2, 1.1, "Structured Streaming\nreadStream (şema açık)\n1 sn micro-batch", "spark")
    box(ax, 8.0, 2.9, 2.4, 1.2, "Q1 ALARM (stateless)\nstream-static join\n|z| > 3 → alarm", "spark")
    box(ax, 8.0, 0.5, 2.4, 1.2, "Q2 PENCERE (stateful)\n1 dk pencere / 30 sn kayma\nwatermark 2 dk", "spark")
    box(ax, 11.0, 2.9, 1.9, 1.2, "Parquet: alarmlar\n+ gecikme ölçümü", "out")
    box(ax, 11.0, 0.5, 1.9, 1.2, "Memory sink\npencere özetleri", "out")
    box(ax, 5.0, 3.55, 2.2, 0.9, "Makine normal profili\n(batch'ten, statik)", "static")
    box(ax, 5.0, 0.15, 2.2, 0.8, "Checkpoint\n(hata toleransı)", "static")
    arrow(ax, (2.1, 2.35), (2.7, 2.35)); arrow(ax, (4.4, 2.35), (5.0, 2.35))
    arrow(ax, (7.2, 2.5), (8.0, 3.4)); arrow(ax, (7.2, 2.2), (8.0, 1.2))
    arrow(ax, (7.2, 4.0), (8.0, 3.8), "join")
    arrow(ax, (10.4, 3.5), (11.0, 3.5)); arrow(ax, (10.4, 1.1), (11.0, 1.1))
    arrow(ax, (7.2, 0.55), (8.0, 0.8), dashed=True)
    ax.set_title("Gerçek zamanlı mimari (Öğrenci 5b) — Spark Structured Streaming, dosya kaynağı",
                 loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(MIMARI / "streaming_mimari.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    batch(); streaming()
    print("reports/mimari/batch_mimari.png, streaming_mimari.png yazıldı")
