"""Öğrenci 1 — Azure PdM veri setini indirir ve doğrular.

Çalıştır:  python -m src.ogrenci1_veri_hazirlama.download
Çıktı   :  data/raw/PdM_*.csv  +  reports/results/veri_dogrulama.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

from src.common.paths import RAW, RESULTS, ensure_dirs, load_config

FILES = {
    "telemetry": "PdM_telemetry.csv",
    "errors": "PdM_errors.csv",
    "maint": "PdM_maint.csv",
    "failures": "PdM_failures.csv",
    "machines": "PdM_machines.csv",
}
EXPECTED_COLS = {
    "telemetry": ["datetime", "machineID", "volt", "rotate", "pressure", "vibration"],
    "errors": ["datetime", "machineID", "errorID"],
    "maint": ["datetime", "machineID", "comp"],
    "failures": ["datetime", "machineID", "failure"],
    "machines": ["machineID", "model", "age"],
}


def download() -> None:
    """Kaggle API ile indirir; dosyalar zaten varsa atlar."""
    if all((RAW / f).exists() for f in FILES.values()):
        print("Dosyalar zaten data/raw içinde, indirme atlandı.")
        return
    slug = load_config()["dataset"]["kaggle_slug"]
    print(f"Kaggle'dan indiriliyor: {slug}")
    from kaggle.api.kaggle_api_extended import KaggleApi  # kimlik ~/.kaggle'dan okunur

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(slug, path=str(RAW), unzip=True, quiet=False)
    # Bazı aynalar dosyaları alt klasöre koyar → data/raw köküne taşı
    for f in FILES.values():
        if not (RAW / f).exists():
            found = list(RAW.rglob(f))
            if found:
                found[0].rename(RAW / f)


def validate() -> dict:
    """Her tablo için satır/sütun/tarih aralığı/makine sayısı kontrolü."""
    report = {"kaynak": "Kaggle: " + load_config()["dataset"]["kaggle_slug"], "tablolar": {}}
    ok = True
    for name, fname in FILES.items():
        path = RAW / fname
        if not path.exists():
            report["tablolar"][name] = {"durum": "EKSIK"}
            ok = False
            continue
        df = pd.read_csv(path)
        info = {
            "dosya": fname,
            "satir": int(len(df)),
            "sutunlar": list(df.columns),
            "sutunlar_beklenen_ile_ayni": list(df.columns) == EXPECTED_COLS[name],
            "boyut_mb": round(path.stat().st_size / 1024**2, 2),
            "makine_sayisi": int(df["machineID"].nunique()),
            "eksik_hucre": int(df.isna().sum().sum()),
            "tekrar_eden_satir": int(df.duplicated().sum()),
        }
        if "datetime" in df.columns:
            dt = pd.to_datetime(df["datetime"])
            info["tarih_min"] = str(dt.min())
            info["tarih_max"] = str(dt.max())
        for cat in ("errorID", "comp", "failure", "model"):
            if cat in df.columns:
                info[f"{cat}_dagilimi"] = {str(k): int(v) for k, v in df[cat].value_counts().sort_index().items()}
        if name == "machines":
            info["age_min"], info["age_max"] = int(df["age"].min()), int(df["age"].max())
        if not info["sutunlar_beklenen_ile_ayni"]:
            ok = False
        report["tablolar"][name] = info
    report["dogrulama_basarili"] = ok
    return report


def main() -> int:
    ensure_dirs()
    download()
    report = validate()
    out = RESULTS / "veri_dogrulama.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, info in report["tablolar"].items():
        if "satir" in info:
            print(f"{name:10s} satır={info['satir']:>8,}  makine={info['makine_sayisi']:>3}  "
                  f"tarih={info.get('tarih_min', '-')} → {info.get('tarih_max', '-')}  "
                  f"sütunlar_ok={info['sutunlar_beklenen_ile_ayni']}")
        else:
            print(f"{name:10s} {info['durum']}")
    print(f"Doğrulama: {'BAŞARILI' if report['dogrulama_basarili'] else 'SORUNLU'} → {out}")
    return 0 if report["dogrulama_basarili"] else 1


if __name__ == "__main__":
    sys.exit(main())
