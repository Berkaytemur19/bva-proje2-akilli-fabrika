"""Öğrenci 1 — Keşifsel veri analizi (EDA) + veri sözlüğü.

Çalıştır:  python -m src.ogrenci1_veri_hazirlama.eda
Çıktılar:
  reports/figures/01_ariza_oncesi_sensorler.png
  reports/figures/02_sensor_dagilim_korelasyon.png
  reports/figures/03_ariza_dagilimlari.png
  reports/figures/04_ariza_oncesi_sapma_isi_haritasi.png
  reports/results/eda_bulgular.json
  reports/veri_sozlugu.md

Not: EDA için pandas yeterli (876K satır belleğe rahat sığar). Büyük ölçekli
işlemler Öğrenci 3'te Spark ile yapılır.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.paths import FIGURES, RAW, REPORTS, RESULTS, ensure_dirs, load_config

# --- Görsel stil (dataviz referans paleti, açık tema) ---
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
CRITICAL = "#e34948"
SENSOR_TR = {"volt": "Gerilim (volt)", "rotate": "Devir (rotate)",
             "pressure": "Basınç (pressure)", "vibration": "Titreşim (vibration)"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "figure.dpi": 110,
})


def load():
    tel = pd.read_csv(RAW / "PdM_telemetry.csv", parse_dates=["datetime"])
    err = pd.read_csv(RAW / "PdM_errors.csv", parse_dates=["datetime"])
    mnt = pd.read_csv(RAW / "PdM_maint.csv", parse_dates=["datetime"])
    fail = pd.read_csv(RAW / "PdM_failures.csv", parse_dates=["datetime"])
    mach = pd.read_csv(RAW / "PdM_machines.csv")
    return tel, err, mnt, fail, mach


def pre_failure_hours(fail: pd.DataFrame, hours: int = 24) -> pd.DataFrame:
    """Her arıza için arızadan önceki `hours` saati (t-hours ... t-1h) satır satır üretir.
    Bu saatler aynı zamanda failure_24h=1 etiketli saatlerdir."""
    offs = pd.to_timedelta(np.arange(1, hours + 1), unit="h")
    rows = fail.loc[fail.index.repeat(hours)].copy()
    rows["datetime"] = rows["datetime"].values - np.tile(offs.values, len(fail))
    return rows.rename(columns={"failure": "comp"})


def fig_pre_failure_series(tel, fail, sensors):
    """Grafik 1: tek bir arızanın öncesindeki 7 gün, 4 sensör (küçük çoklu grafik)."""
    # 7 gün geçmişi olan ve aynı makinede önceki 7 günde başka arıza olmayan ilk vibration arızası
    cand = fail.sort_values("datetime")
    pick = None
    for _, r in cand.iterrows():
        prev = fail[(fail.machineID == r.machineID) & (fail.datetime < r.datetime) &
                    (fail.datetime > r.datetime - pd.Timedelta(days=7))]
        if r.datetime > pd.Timestamp("2015-01-15") and prev.empty and r.failure == "comp4":
            pick = r
            break
    if pick is None:
        pick = cand.iloc[len(cand) // 2]
    t0 = pick.datetime
    win = tel[(tel.machineID == pick.machineID) & (tel.datetime > t0 - pd.Timedelta(days=7)) &
              (tel.datetime <= t0 + pd.Timedelta(hours=12))]
    fig, axes = plt.subplots(4, 1, figsize=(9, 7.5), sharex=True)
    for ax, s in zip(axes, sensors):
        ax.plot(win.datetime, win[s], color=SERIES[0], linewidth=1.2)
        ax.plot(win.datetime, win[s].rolling(24, min_periods=1).mean(), color=INK2, linewidth=2, alpha=0.8)
        ax.axvline(t0, color=CRITICAL, linewidth=2)
        ax.axvspan(t0 - pd.Timedelta(hours=24), t0, color=CRITICAL, alpha=0.08, linewidth=0)
        ax.set_ylabel(SENSOR_TR[s], fontsize=8)
    axes[0].set_title(f"Makine {pick.machineID}: {pick.failure} arızası öncesi 7 gün "
                      "\n(ince: saatlik · kalın: 24 saatlik ortalama · kırmızı çizgi: arıza anı · gölge: son 24 saat)",
                      loc="left", fontsize=9.5)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGURES / "01_ariza_oncesi_sensorler.png")
    plt.close(fig)
    return {"makine": int(pick.machineID), "ariza_zamani": str(t0), "bilesen": pick.failure}


def fig_distributions(tel, sensors):
    """Grafik 2: sensör dağılımları + korelasyon matrisi."""
    corr = tel[sensors].corr()
    fig = plt.figure(figsize=(11, 5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.1])
    for i, s in enumerate(sensors):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax.hist(tel[s], bins=80, color=SERIES[0], edgecolor=SURFACE, linewidth=0.3)
        ax.set_title(SENSOR_TR[s], loc="left", fontsize=9)
        ax.set_yticks([])
    ax = fig.add_subplot(gs[:, 2])
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(sensors)), sensors, rotation=30)
    ax.set_yticks(range(len(sensors)), sensors)
    ax.grid(False)
    for i in range(len(sensors)):
        for j in range(len(sensors)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(corr.values[i, j]) > 0.6 else INK)
    ax.set_title("Pearson korelasyonu", loc="left", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle("Sensör dağılımları (876.100 saatlik ölçüm)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_sensor_dagilim_korelasyon.png")
    plt.close(fig)
    return {k: {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in corr.to_dict().items()}


def fig_failure_dist(fail, mach):
    """Grafik 3: arıza sayısı — bileşen / model / yaş grubu (+ makine başına oran)."""
    f = fail.merge(mach, on="machineID")
    by_comp = fail.failure.value_counts().sort_index()
    per_model = (f.groupby("model").size() / mach.groupby("model").size()).sort_index()
    mach = mach.assign(age_grp=pd.cut(mach.age, [-1, 5, 10, 15, 20], labels=["0-5", "6-10", "11-15", "16-20"]))
    f = f.merge(mach[["machineID", "age_grp"]], on="machineID")
    per_age = (f.groupby("age_grp", observed=False).size() / mach.groupby("age_grp", observed=False).size())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, data, title in [(axes[0], by_comp, "Bileşene göre arıza sayısı"),
                            (axes[1], per_model, "Makine başına arıza (modele göre)"),
                            (axes[2], per_age, "Makine başına arıza (yaş grubuna göre)")]:
        bars = ax.bar(data.index.astype(str), data.values, color=SERIES[0], width=0.6, edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.1f" if data.dtype.kind == "f" else "%d", fontsize=8, color=INK2, padding=2)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_ariza_dagilimlari.png")
    plt.close(fig)
    return ({k: int(v) for k, v in by_comp.items()},
            {k: round(float(v), 2) for k, v in per_model.items()},
            {str(k): round(float(v), 2) for k, v in per_age.items()},
            {k: int(v) for k, v in mach.groupby("model").size().items()})


def pre_failure_deviation(tel, fail, sensors):
    """Diagnostic: arızadan önceki 24 saatte her sensör, makinenin normaline göre kaç std sapıyor?
    (z = (değer - makine ortalaması) / makine std) → bileşen × sensör ortalaması."""
    stats = tel.groupby("machineID")[sensors].agg(["mean", "std"])
    z = tel[["machineID", "datetime"]].copy()
    for s in sensors:
        m = tel.machineID.map(stats[(s, "mean")])
        sd = tel.machineID.map(stats[(s, "std")])
        z[s] = (tel[s] - m) / sd
    pre = pre_failure_hours(fail, 24).merge(z, on=["machineID", "datetime"], how="inner")
    table = pre.groupby("comp")[sensors].mean()
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    im = ax.imshow(table.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(sensors)), sensors)
    ax.set_yticks(range(len(table)), table.index)
    ax.grid(False)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, f"{table.values[i, j]:+.2f}", ha="center", va="center", fontsize=9, color="white" if abs(table.values[i, j]) > 1.2 else INK)
    fig.colorbar(im, ax=ax, label="ortalama z-skoru")
    ax.set_title("Arızadan önceki 24 saatte sensör sapması\n(makinenin kendi normaline göre, std cinsinden)",
                 loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_ariza_oncesi_sapma_isi_haritasi.png")
    plt.close(fig)
    return {c: {s: round(float(v), 3) for s, v in row.items()} for c, row in table.iterrows()}


def error_timing(tel, err, fail):
    """Hata kodları arızadan önceki 24 saatte yoğunlaşıyor mu? (lift = oran / taban oran)"""
    pre = pre_failure_hours(fail, 24)[["machineID", "datetime"]].drop_duplicates()
    pre["pre"] = 1
    base_rate = len(pre) / len(tel)  # tüm makine-saatlerin ne kadarı "arıza öncesi 24s"
    e = err.merge(pre, on=["machineID", "datetime"], how="left").fillna({"pre": 0})
    out = {"arizaya_24s_kala_saat_orani": round(base_rate, 4)}
    for eid, g in e.groupby("errorID"):
        share = g.pre.mean()
        out[eid] = {"adet": int(len(g)), "ariza_oncesi_24s_orani": round(float(share), 4),
                    "lift": round(float(share / base_rate), 2)}
    return out, base_rate


def write_dictionary(tel, err, mnt, fail, mach, sensors):
    desc = tel[sensors].describe().T
    lines = ["# Veri Sözlüğü — Microsoft Azure Predictive Maintenance", "",
             "> Otomatik üretildi: `python -m src.ogrenci1_veri_hazirlama.eda`. Kaynak: Kaggle "
             "`arnabbiswas1/microsoft-azure-predictive-maintenance`. Veri seti Microsoft tarafından "
             "**simüle edilmiş** (sentetik) bir senaryodur.", "",
             "| Tablo | Sütun | Tip | Anlam / birim | Aralık / değerler |", "|---|---|---|---|---|"]
    dt_rng = f"{tel.datetime.min()} → {tel.datetime.max()}"
    lines.append(f"| telemetry | datetime | zaman damgası | Ölçüm saati (saate yuvarlanmış) | {dt_rng} |")
    lines.append(f"| telemetry | machineID | int | Makine kimliği | 1–{tel.machineID.max()} |")
    meaning = {"volt": "Elektriksel gerilim (akım/gerilim tarafı)", "rotate": "Devir/dönüş hızı",
               "pressure": "Basınç", "vibration": "Titreşim"}
    for s in sensors:
        d = desc.loc[s]
        lines.append(f"| telemetry | {s} | float | {meaning[s]} (birim veri setinde belirtilmemiş) | "
                     f"min {d['min']:.1f} · ort {d['mean']:.1f} · std {d['std']:.1f} · max {d['max']:.1f} |")
    lines += [
        f"| errors | errorID | kategori | Makineyi durdurmayan hata olayı | {', '.join(sorted(err.errorID.unique()))} ({len(err):,} kayıt) |",
        f"| maint | comp | kategori | Bileşen değişimi (planlı + arıza sonrası) | {', '.join(sorted(mnt.comp.unique()))} ({len(mnt):,} kayıt, {mnt.datetime.min().date()} → {mnt.datetime.max().date()}) |",
        f"| failures | failure | kategori | Arıza nedeniyle bileşen değişimi | {', '.join(sorted(fail.failure.unique()))} ({len(fail):,} kayıt) |",
        f"| machines | model | kategori | Makine modeli | {', '.join(sorted(mach.model.unique()))} |",
        f"| machines | age | int | Makine yaşı (yıl) | {mach.age.min()}–{mach.age.max()} |",
        "", "**Not:** Hocanın listesindeki *sıcaklık* bu veri setinde yoktur; titreşim, basınç ve "
        "elektriksel ölçüm (volt) vardır. errors/maint/failures tabloları telemetri ile "
        "`(machineID, datetime)` üzerinden birleştirilir.",
    ]
    (REPORTS / "veri_sozlugu.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ensure_dirs()
    sensors = load_config()["dataset"]["sensors"]
    tel, err, mnt, fail, mach = load()

    pos = pre_failure_hours(fail, 24)[["machineID", "datetime"]].drop_duplicates()
    pos = pos.merge(tel[["machineID", "datetime"]], on=["machineID", "datetime"])
    res = {
        "telemetri_satir": int(len(tel)),
        "pozitif_oran_failure_24h": round(len(pos) / len(tel), 5),
        "pozitif_satir_failure_24h": int(len(pos)),
        "sensor_ozet": {s: {k: round(float(v), 3) for k, v in tel[s].describe().items()} for s in sensors},
    }
    res["grafik1"] = fig_pre_failure_series(tel, fail, sensors)
    res["korelasyon"] = fig_distributions(tel, sensors)
    (res["ariza_bilesen"], res["ariza_makine_basina_model"],
     res["ariza_makine_basina_yas"], res["makine_sayisi_model"]) = fig_failure_dist(fail, mach)
    res["ariza_oncesi_24s_z_sapma"] = pre_failure_deviation(tel, fail, sensors)
    res["hata_kodu_zamanlamasi"], _ = error_timing(tel, err, fail)
    res["ayni_saatte_birden_fazla_bilesen_arizasi"] = int(fail.duplicated(["machineID", "datetime"], keep=False).sum())
    write_dictionary(tel, err, mnt, fail, mach, sensors)

    (RESULTS / "eda_bulgular.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("sensor_ozet",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
