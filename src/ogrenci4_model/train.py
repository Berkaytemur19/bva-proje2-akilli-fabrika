"""Öğrenci 4 — Ana model: "sonraki 24 saatte arıza olacak mı?" (Spark MLlib).

Akış:
 1) Zamana göre ayrım: train ≤ 30 Eylül, test ≥ 2 Ekim (arada 24s boşluk → etiket sızıntısı yok).
 2) Karar eşiği TEST'e bakmadan seçilir: train'in Ocak–Temmuz kısmıyla model kurulur, Ağustos–Eylül
    (doğrulama) üzerinde F1'i en yüksek yapan eşik seçilir.
 3) Model tüm train ile yeniden eğitilir, test üzerinde değerlendirilir.
 4) Random Forest (ana) + Logistic Regression (baseline). Sınıf dengesizliği → weightCol.
 5) Prescriptive çıktılar: eşik takası tablosu, en riskli 10 makine listesi, özellik önemi.

Çalıştır:  python -m src.ogrenci4_model.train [boyut=M]
"""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F
from sklearn.metrics import precision_recall_curve

from src.common.paths import DATA, FIGURES, GOLD, RAW, RESULTS, load_config
from src.common.spark_session import get_spark
from src.ogrenci3_spark_aggregation.features import feature_groups
from src.ogrenci4_model import evaluate as ev

LABEL = ev.LABEL
VAL_START, TRAIN_INNER_END = "2015-08-02 00:00:00", "2015-07-31 23:00:00"
RF_PARAMS = dict(numTrees=60, maxDepth=10, subsamplingRate=0.7, featureSubsetStrategy="sqrt")


def all_features(cfg):
    return [c for cols in feature_groups(cfg).values() for c in cols]


def load_splits(spark, size, cfg):
    gold = spark.read.parquet(str(GOLD / size)).fillna(0, subset=all_features(cfg))
    sp = cfg["split"]
    train = gold.filter(F.col("datetime") <= sp["train_end"])
    test = gold.filter(F.col("datetime") >= sp["test_start"])
    return train, test


def with_weights(df):
    """Dengeli ağırlık: w = N / (2 · N_sınıf) → nadir pozitif sınıf ~25× ağırlık alır."""
    counts = {r[LABEL]: r["count"] for r in df.groupBy(LABEL).count().collect()}
    n = sum(counts.values())
    w0, w1 = n / (2 * counts.get(0, 1)), n / (2 * counts.get(1, 1))
    return df.withColumn("w", F.when(F.col(LABEL) == 1, w1).otherwise(w0))


def build_pipeline(cols, algo="rf", seed=42):
    va = VectorAssembler(inputCols=cols, outputCol="features")
    if algo == "rf":
        clf = RandomForestClassifier(labelCol=LABEL, featuresCol="features", weightCol="w", seed=seed, **RF_PARAMS)
        return Pipeline(stages=[va, clf])
    sc = StandardScaler(inputCol="features", outputCol="scaled", withMean=True, withStd=True)
    clf = LogisticRegression(labelCol=LABEL, featuresCol="scaled", weightCol="w", maxIter=100, regParam=0.01)
    return Pipeline(stages=[va, sc, clf])


def fit(train, cols, algo="rf", seed=42):
    t0 = time.perf_counter()
    model = build_pipeline(cols, algo, seed).fit(with_weights(train))
    return model, time.perf_counter() - t0


def run_model(train, test, cols, algo, seed):
    """Doğrulamada eşik seç → tüm train ile eğit → test metrikleri."""
    inner = train.filter(F.col("datetime") <= TRAIN_INNER_END)
    val = train.filter(F.col("datetime") >= VAL_START)
    m_val, _ = fit(inner, cols, algo, seed)
    thr = ev.best_f1_threshold(ev.to_pandas(m_val.transform(val)))
    model, t_train = fit(train, cols, algo, seed)
    pred = model.transform(test).cache()
    res = {"pr_auc": round(ev.pr_auc(pred), 4), "roc_auc": round(ev.roc_auc(pred), 4),
           "esik_dogrulamadan": thr, "egitim_sn": round(t_train, 1)}
    pdf = ev.to_pandas(pred)
    pred.unpersist()
    return model, res, pdf


def main(size="M"):
    cfg = load_config()
    spark = get_spark("train")
    cols = all_features(cfg)
    train, test = load_splits(spark, size, cfg)
    train, test = train.cache(), test.cache()
    n_tr, n_te = train.count(), test.count()
    pos_te = test.filter(F.col(LABEL) == 1).count()
    failures = pd.read_csv(RAW / "PdM_failures.csv", parse_dates=["datetime"])
    print(f"[{size}] train={n_tr:,}  test={n_te:,}  test pozitif oranı={pos_te / n_te:.4f}  özellik={len(cols)}")

    rows, preds = [], {}
    for algo, name in (("lr", "LogisticRegression (baseline)"), ("rf", "RandomForest")):
        model, res, pdf = run_model(train, test, cols, algo, cfg["seed"])
        m = ev.metrics_at(pdf, res["esik_dogrulamadan"])
        er = ev.event_recall(pdf, failures, res["esik_dogrulamadan"]) if size in ("S", "M") else {}
        row = {"model": name, "boyut": size, "ozellik_sayisi": len(cols), "train_satir": n_tr, "test_satir": n_te,
               "rastgele_model_pr_auc": round(pos_te / n_te, 4), **res, **m, **er}
        rows.append(row)
        preds[algo] = (model, pdf)
        print(json.dumps(row, ensure_ascii=False))
    pd.DataFrame(rows).to_csv(RESULTS / "model_sonuclari.csv", index=False)

    rf_model, pdf = preds["rf"]
    thr = rows[1]["esik_dogrulamadan"]
    rf_model.write().overwrite().save(str(DATA / "models" / f"rf_{size}"))
    json.dump({"esik": thr, "ozellikler": cols}, open(DATA / "models" / f"rf_{size}_meta.json", "w"))

    # Eşik takası (prescriptive): yanlış alarm ↔ kaçırılan arıza
    tradeoff = pd.DataFrame([{**ev.metrics_at(pdf, t), **ev.event_recall(pdf, failures, t)}
                             for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)])
    tradeoff.to_csv(RESULTS / "esik_takasi.csv", index=False)

    # En riskli 10 makine (test döneminde örnek an)
    t_ex = pd.Timestamp("2015-10-15 06:00:00")
    top = (pdf[pdf.datetime == t_ex].sort_values("p1", ascending=False).head(10)
           [["machineID", "p1", LABEL, "next_fail_comp"]].rename(columns={"p1": "risk_skoru"}))
    top["risk_skoru"] = top.risk_skoru.round(3)
    top.to_csv(RESULTS / "riskli_makineler_2015-10-15.csv", index=False)

    # Özellik önemi (Random Forest)
    imp = pd.Series(rf_model.stages[-1].featureImportances.toArray(), index=cols).sort_values(ascending=False)
    grp_of = {c: g for g, cs in feature_groups(cfg).items() for c in cs}
    imp_df = imp.rename("onem").reset_index().rename(columns={"index": "ozellik"})
    imp_df["grup"] = imp_df.ozellik.map(grp_of)
    imp_df.to_csv(RESULTS / "ozellik_onemi.csv", index=False)
    plot_results(pdf, preds["lr"][1], thr, imp_df, rows)
    print("eşik takası:\n", tradeoff[["esik", "precision", "recall", "f1", "gunluk_alarm_saati", "olay_recall"]].to_string(index=False))
    print("en riskli 10:\n", top.to_string(index=False))
    print("ilk 10 özellik:\n", imp_df.head(10).to_string(index=False))
    spark.stop()


def plot_results(pdf_rf, pdf_lr, thr, imp_df, rows):
    from src.ogrenci1_veri_hazirlama.eda import INK2, SERIES, SURFACE  # stil
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.2, 0.8, 1.3]})
    ax = axes[0]
    for i, (pdf, r) in enumerate(((pdf_lr, rows[0]), (pdf_rf, rows[1]))):
        p, rc, _ = precision_recall_curve(pdf[LABEL], pdf.p1)
        ax.plot(rc, p, color=SERIES[i], linewidth=2, label=f"{r['model'].split(' ')[0]} (PR-AUC {r['pr_auc']:.3f})")
    m = ev.metrics_at(pdf_rf, thr)
    ax.scatter([m["recall"]], [m["precision"]], s=70, color=SERIES[1], edgecolor=INK2, zorder=5)
    ax.annotate(f"seçilen eşik {thr:.2f}\nP={m['precision']:.2f} R={m['recall']:.2f}", (m["recall"], m["precision"]),
                textcoords="offset points", xytext=(-110, -30), fontsize=8, color=INK2)
    ax.axhline(rows[1]["rastgele_model_pr_auc"], color=INK2, linestyle=":", linewidth=1)
    ax.text(0.01, rows[1]["rastgele_model_pr_auc"] + 0.02, "rastgele model", fontsize=7.5, color=INK2)
    ax.set_xlabel("Recall (yakalanan arıza saatleri)"); ax.set_ylabel("Precision (doğru alarm oranı)")
    ax.set_title("PR eğrisi — test (Ekim–Aralık)", loc="left"); ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(cm, cmap="Blues", norm=matplotlib.colors.LogNorm())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > cm.max() / 20 else "#0b0b0b")
    ax.set_xticks([0, 1], ["tahmin: 0", "tahmin: 1"]); ax.set_yticks([0, 1], ["gerçek: 0", "gerçek: 1"])
    ax.grid(False); ax.set_title(f"Confusion matrix (RF, eşik {thr:.2f})", loc="left")
    ax = axes[2]
    top = imp_df.head(15).iloc[::-1]
    gcol = {"G1": SERIES[0], "G2": SERIES[1], "G3": SERIES[2], "G4": SERIES[3], "G5": "#e87ba4"}
    ax.barh(top.ozellik, top.onem, color=[gcol[g] for g in top.grup], edgecolor=SURFACE, linewidth=1.5)
    for g, c in gcol.items():
        ax.barh([], [], color=c, label={"G1": "G1 ham", "G2": "G2 pencere", "G3": "G3 hata", "G4": "G4 bakım", "G5": "G5 makine"}[g])
    ax.legend(frameon=False, fontsize=7.5, loc="lower right"); ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="y", visible=False); ax.set_title("RF özellik önemi (ilk 15)", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "08_pr_egrisi_confusion_onem.png")
    plt.close(fig)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["M"]))
