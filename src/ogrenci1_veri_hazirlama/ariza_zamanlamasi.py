"""Öğrenci 1 — Arıza öncesi zamanlama analizi (diagnostic): sinyaller arızadan kaç saat önce başlıyor?

  1) Her hata kaydı için sonraki arızaya kalan saat → dağılım
  2) Arızadan k saat önce, ilgili sensörün (comp1→volt, comp2→rotate, comp3→pressure, comp4→vibration)
     makine-z sapması → sapma ne zaman başlıyor?

Bu analiz Ö4'teki çok yüksek PR-AUC'un NEDENİNİ açıklar (veri setinin simülasyon izi).

Çalıştır:  python -m src.ogrenci1_veri_hazirlama.ariza_zamanlamasi
Çıktı   :  reports/results/ariza_oncesi_zamanlama.json
"""
import json

import numpy as np
import pandas as pd

from src.common.paths import RAW, RESULTS

SENS = {"comp1": "volt", "comp2": "rotate", "comp3": "pressure", "comp4": "vibration"}


def main():
    f = pd.read_csv(RAW / "PdM_failures.csv", parse_dates=["datetime"])
    e = pd.read_csv(RAW / "PdM_errors.csv", parse_dates=["datetime"]).sort_values("datetime")
    t = pd.read_csv(RAW / "PdM_telemetry.csv", parse_dates=["datetime"])
    fe = f[["machineID", "datetime"]].drop_duplicates().sort_values("datetime")

    m = pd.merge_asof(e, fe.rename(columns={"datetime": "ft"}), left_on="datetime", right_on="ft",
                      by="machineID", direction="forward")
    h = ((m.ft - m.datetime).dt.total_seconds() / 3600).dropna()
    bins = [-0.1, 0, 6, 12, 18, 23, 24, 36, 48, 72, 168, 1e9]
    dist = {str(k): int(v) for k, v in pd.cut(h, bins).value_counts(sort=False).items()}

    pairs = f.merge(e.rename(columns={"datetime": "et"}), on="machineID")
    pairs["h"] = (pairs.datetime - pairs.et).dt.total_seconds() / 3600
    with_err = pairs[(pairs.h > 0) & (pairs.h <= 24)][["machineID", "datetime"]].drop_duplicates()
    events = f[["machineID", "datetime"]].drop_duplicates()

    st = t.groupby("machineID")[list(SENS.values())].agg(["mean", "std"])
    lag_z = {}
    for k in [1, 6, 12, 23, 24, 25, 36, 48, 60, 72, 96]:
        row = {}
        for comp, s in SENS.items():
            x = f[f.failure == comp].assign(datetime=lambda d: d.datetime - pd.Timedelta(hours=k))
            x = x.merge(t[["machineID", "datetime", s]], on=["machineID", "datetime"])
            z = (x[s] - x.machineID.map(st[(s, "mean")])) / x.machineID.map(st[(s, "std")])
            row[f"{comp}_{s}"] = round(float(np.abs(z.mean())), 3)
        lag_z[str(k)] = row

    out = {"hata_sonraki_arizaya_kalan_saat_dagilimi": dist,
           "tam_24_saat_once_hata_sayisi": int((h == 24).sum()),
           "toplam_hata_kaydi": int(len(e)),
           "onceki_24s_en_az_bir_hata_olan_ariza_olayi": int(len(with_err)),
           "toplam_ariza_olayi_(makine,saat)": int(len(events)),
           "ariza_oncesi_k_saat_ilgili_sensor_abs_z": lag_z}
    (RESULTS / "ariza_oncesi_zamanlama.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
