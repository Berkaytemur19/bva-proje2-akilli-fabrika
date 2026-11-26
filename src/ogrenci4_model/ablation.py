"""Öğrenci 4 — Ablation deneyleri: "Arıza tahmini için hangi veriler gerçekten değerlidir?"

Her deney aynı Random Forest (sabit seed, aynı zaman ayrımı) ile sadece GİRDİ özelliklerini değiştirir.
Ana metrik PR-AUC (eşikten bağımsız). Bileşen bazlı AP: pozitiflerden sadece o bileşenin arızasına
giden saatler + tüm negatifler → "bu özellik seti compX arızasını ne kadar iyi haber veriyor?"

  A  Kümülatif veri kaynağı : G1 · G1+G2 · G1+G2+G3 · G1–G4 · G1–G5 · sensörsüz (G3+G4+G5) · sadece G3
  B  Drop-one-sensor        : (i) tam modelden  (ii) sadece-sensör modelinden (G1+G2) bir sensörü çıkar
  C  Pencere boyutu         : G1 · G1+3s · G1+24s · G1+3s+24s   (sadece sensör)
  D  Veri boyutu            : S / M / L — tam model ve sadece-sensör modeli (PR-AUC + eğitim süresi)
  (E kalite deneyi Öğrenci 2'de: kirli vs temiz)

Çalıştır:  python -m src.ogrenci4_model.ablation [A B C D]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from sklearn.metrics import average_precision_score

from src.common.paths import FIGURES, RESULTS, load_config
from src.common.spark_session import get_spark
from src.ogrenci3_spark_aggregation.features import feature_groups
from src.ogrenci4_model import evaluate as ev
from src.ogrenci4_model.train import fit, load_splits

COMPS = ["comp1", "comp2", "comp3", "comp4"]


def comp_ap(pdf: pd.DataFrame) -> dict:
    out = {}
    for c in COMPS:
        sub = pdf[(pdf[ev.LABEL] == 0) | pdf.next_fail_comp.str.contains(c)]
        out[f"ap_{c}"] = round(float(average_precision_score(sub[ev.LABEL], sub.p1)), 4)
    return out


def run(spark_splits, deney, ad, cols, seed, size="M"):
    train, test = spark_splits[size]
    model, t = fit(train, cols, "rf", seed)
    pred = model.transform(test).cache()
    row = {"deney": deney, "ad": ad, "boyut": size, "ozellik_sayisi": len(cols),
           "pr_auc": round(ev.pr_auc(pred), 4), "roc_auc": round(ev.roc_auc(pred), 4), "egitim_sn": round(t, 1)}
    row.update(comp_ap(ev.to_pandas(pred)))
    pred.unpersist()
    print(row, flush=True)
    return row


def main(which):
    cfg = load_config()
    seed = cfg["seed"]
    G = feature_groups(cfg)
    sensors = cfg["dataset"]["sensors"]
    spark = get_spark("ablation")
    sizes = ["S", "M", "L"] if "D" in which else ["M"]
    splits = {}
    for s in sizes:
        tr, te = load_splits(spark, s, cfg)
        splits[s] = (tr.cache(), te.cache())
    sensor_only = G["G1"] + G["G2"]
    full = sum(G.values(), [])

    def drop_sensor(cols, s):
        return [c for c in cols if not c.startswith(s)]

    rows = []
    if "A" in which:
        for ad, cols in [("G1 ham sensör", G["G1"]),
                         ("G1+G2 +pencere", sensor_only),
                         ("G1+G2+G3 +hata logu", sensor_only + G["G3"]),
                         ("G1-G4 +bakım", sensor_only + G["G3"] + G["G4"]),
                         ("G1-G5 hepsi", full),
                         ("G3+G4+G5 sensörsüz", G["G3"] + G["G4"] + G["G5"]),
                         ("G3 sadece hata logu", G["G3"])]:
            rows.append(run(splits, "A_kumulatif", ad, cols, seed))
    if "B" in which:
        for base_ad, base in (("tam", full), ("sensör", sensor_only)):
            for s in sensors:
                rows.append(run(splits, f"B_drop_{base_ad}", f"-{s}", drop_sensor(base, s), seed))
    if "C" in which:
        w3 = [c for c in G["G2"] if c.endswith("_3h") or c.endswith("_delta1")]
        w24 = [c for c in G["G2"] if c.endswith("_24h") or c.endswith("_dev24")]
        for ad, cols in [("ham (pencere yok)", G["G1"]), ("ham + 3s", G["G1"] + w3),
                         ("ham + 24s", G["G1"] + w24), ("ham + 3s + 24s", sensor_only)]:
            rows.append(run(splits, "C_pencere", ad, cols, seed))
    if "D" in which:
        for s in ["S", "M", "L"]:
            for ad, cols in (("tam model", full), ("sadece sensör", sensor_only)):
                r = run(splits, "D_boyut", ad, cols, seed, size=s)
                r["train_satir"] = splits[s][0].count()
                rows.append(r)

    if "E" in which:  # veri kalitesi: aynı model, orijinal / kirli / temizlenmiş telemetri ile
        from src.common.paths import GOLD, SILVER
        from src.ogrenci3_spark_aggregation.features import build_features
        for tag, tel_path in (("dirty", SILVER / "M_dirty" / "telemetry"), ("clean", SILVER / "M_clean" / "telemetry")):
            build_features(spark, "M", cfg, tel_path=tel_path).write.mode("overwrite").parquet(str(GOLD / f"M_{tag}"))
            tr, te = load_splits(spark, f"M_{tag}", cfg)
            splits[tag] = (tr.cache(), te.cache())
        for tag, label in (("M", "orijinal"), ("dirty", "kirli (enjekte)"), ("clean", "kirli → temizlenmiş")):
            for ad, cols in (("tam model", full), ("sadece sensör", sensor_only)):
                r = run(splits, "E_kalite", f"{label} · {ad}", cols, seed, size=tag)
                rows.append(r)

    new = pd.DataFrame(rows)
    out = RESULTS / "ablation.csv"
    if out.exists():  # aynı deney tekrar çalıştıysa eskisinin yerine yaz
        old = pd.read_csv(out)
        new = pd.concat([old[~old.deney.isin(new.deney.unique())], new], ignore_index=True)
    new.to_csv(out, index=False)
    plot(new)
    spark.stop()


def plot(df):
    from src.ogrenci1_veri_hazirlama.eda import INK2, SERIES, SURFACE
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    # A
    ax = axes[0, 0]
    a = df[df.deney == "A_kumulatif"]
    if len(a):
        bars = ax.barh(a.ad[::-1], a.pr_auc[::-1], color=SERIES[0], edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, color=INK2, padding=3)
        ax.set_xlim(0, 1.1); ax.grid(axis="y", visible=False)
        ax.set_title("A) Veri kaynağına göre PR-AUC (M, test Ekim–Aralık)", loc="left")
    # B — sadece sensör modelinden drop-one, bileşen bazlı AP
    ax = axes[0, 1]
    b = df[df.deney == "B_drop_sensör"]
    base = df[(df.deney == "A_kumulatif") & (df.ad == "G1+G2 +pencere")]
    if len(b) and len(base):
        mat = np.array([[100 * (r[f"ap_{c}"] / base.iloc[0][f"ap_{c}"] - 1) for c in COMPS] for _, r in b.iterrows()])
        im = ax.imshow(mat, cmap="RdBu", vmin=-100, vmax=100)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:+.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if abs(mat[i, j]) > 55 else "#0b0b0b")
        ax.set_xticks(range(4), [f"{c}\narızası" for c in COMPS])
        ax.set_yticks(range(len(b)), [f"{a} çıkarıldı" for a in b.ad])
        ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8, label="AP göreli değişim (%)")
        ax.set_title("B) Sensör çıkarınca bileşen AP'si (% değişim)\n(sadece-sensör modeli G1+G2, M)", loc="left")
    # C
    ax = axes[1, 0]
    c = df[df.deney == "C_pencere"]
    if len(c):
        x = np.arange(len(c)); w = 0.16
        ax.bar(x - 2 * w, c.pr_auc, w, label="PR-AUC (genel)", color=INK2, edgecolor=SURFACE)
        for k, comp in enumerate(COMPS):
            ax.bar(x + (k - 1) * w, c[f"ap_{comp}"], w, label=f"AP {comp}", color=SERIES[k], edgecolor=SURFACE)
        ax.set_xticks(x, c.ad); ax.set_ylim(0, 0.3); ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, fontsize=7.5, ncol=5, loc="upper left")
        ax.set_title("C) Ham değer mi, zaman bağlamı mı? (sadece sensör, M)", loc="left")
    # D
    ax = axes[1, 1]
    d = df[df.deney == "D_boyut"]
    if len(d):
        for k, ad in enumerate(("tam model", "sadece sensör")):
            dd = d[d.ad == ad].set_index("boyut").loc[["S", "M", "L"]]
            ax.plot(dd.train_satir, dd.pr_auc, marker="o", markersize=8, linewidth=2, color=SERIES[k], label=f"{ad} — PR-AUC")
            for bx, (xv, yv, tv) in enumerate(zip(dd.train_satir, dd.pr_auc, dd.egitim_sn)):
                ax.annotate(f"{yv:.3f}\n({tv:.0f} sn)", (xv, yv), textcoords="offset points", xytext=(0, -28 if k else 8),
                            ha="center", fontsize=7.5, color=INK2)
        ax.set_xscale("log"); ax.set_ylim(0, 1.1); ax.set_xlabel("eğitim satırı (log)")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.set_title("D) Veri boyutu: PR-AUC (parantez: eğitim süresi)", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "07_ablation.png")
    plt.close(fig)

    e = df[df.deney == "E_kalite"]
    if len(e):
        fig, ax = plt.subplots(figsize=(8, 3.6))
        bars = ax.barh(e.ad[::-1], e.pr_auc[::-1], color=[SERIES[0] if "tam" in a else SERIES[1] for a in e.ad[::-1]],
                       edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, color=INK2, padding=3)
        ax.set_xlim(0, 1.1); ax.grid(axis="y", visible=False)
        ax.set_title("E) Veri kalitesinin model başarısına etkisi (PR-AUC, M)", loc="left")
        fig.tight_layout()
        fig.savefig(FIGURES / "07e_kalite_etkisi.png")
        plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["plot"]:  # sadece grafikleri sonuç dosyasından yeniden çiz
        plot(pd.read_csv(RESULTS / "ablation.csv"))
    else:
        main(sys.argv[1:] or ["A", "B", "C", "D"])
