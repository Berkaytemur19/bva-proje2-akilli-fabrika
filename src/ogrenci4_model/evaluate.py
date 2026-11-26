"""Öğrenci 4 — Değerlendirme yardımcıları.

PR-AUC (Precision-Recall eğrisi altındaki alan): Pozitif sınıf nadir olduğunda accuracy ve ROC-AUC
iyimser görünür; PR-AUC "alarm verdiğimde ne kadar haklıyım (precision)" ile "arızaların ne kadarını
yakalıyorum (recall)" dengesini ölçer. Rastgele bir modelin PR-AUC'u ≈ pozitif oranıdır (bizde ~0,02).
"""
import numpy as np
import pandas as pd
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

LABEL = "failure_24h"


def add_p1(pred):
    return pred.withColumn("p1", vector_to_array("probability")[1])


def pr_auc(pred) -> float:
    return BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="probability",
                                         metricName="areaUnderPR").evaluate(pred)


def roc_auc(pred) -> float:
    return BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="probability",
                                         metricName="areaUnderROC").evaluate(pred)


def to_pandas(pred) -> pd.DataFrame:
    """Sadece küçük sütunlar driver'a çekilir (test ~220K satır × 5 sütun → birkaç MB)."""
    return add_p1(pred).select("machineID", "datetime", LABEL, "p1", "next_fail_comp").toPandas()


def metrics_at(pdf: pd.DataFrame, thr: float) -> dict:
    y, yhat = pdf[LABEL].values, (pdf.p1.values >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    days = pdf.datetime.dt.normalize().nunique()
    return {"esik": round(thr, 3), "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "accuracy": round((tp + tn) / len(y), 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "gunluk_alarm_saati": round((tp + fp) / days, 1)}


def best_f1_threshold(pdf: pd.DataFrame) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    return float(max(grid, key=lambda t: metrics_at(pdf, t)["f1"]))


def event_recall(pdf: pd.DataFrame, failures: pd.DataFrame, thr: float) -> dict:
    """Arıza OLAYI bazında: her arızadan önceki 24 saatte en az bir alarm verildi mi?"""
    failures = failures[failures.machineID.isin(pdf.machineID.unique())]  # sadece bu veri setindeki makineler
    f = failures[(failures.datetime >= pdf.datetime.min() + pd.Timedelta(hours=24)) &
                 (failures.datetime <= pdf.datetime.max())][["machineID", "datetime"]].drop_duplicates()
    alarms = pdf[pdf.p1 >= thr][["machineID", "datetime"]]
    caught, lead = 0, []
    for m, t in f.itertuples(index=False):
        a = alarms[(alarms.machineID == m) & (alarms.datetime < t) & (alarms.datetime >= t - pd.Timedelta(hours=24))]
        if len(a):
            caught += 1
            lead.append((t - a.datetime.min()).total_seconds() / 3600)
    return {"test_ariza_olayi": int(len(f)), "yakalanan_olay": caught,
            "olay_recall": round(caught / len(f), 4) if len(f) else None,
            "medyan_erken_uyari_saat": float(np.median(lead)) if lead else None}
