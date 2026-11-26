"""Projedeki tüm sabit yollar. Başka hiçbir dosyada yol yazılmaz, buradan alınır."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
SCALED = DATA / "scaled"
STREAM_IN = DATA / "stream_in"
CHECKPOINTS = DATA / "checkpoints"

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RESULTS = REPORTS / "results"
MIMARI = REPORTS / "mimari"

CONFIG_FILE = ROOT / "config.yaml"


def load_config() -> dict:
    """config.yaml dosyasını sözlük olarak döndürür."""
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs() -> None:
    """Gerekli klasörleri yoksa oluşturur."""
    for p in [RAW, BRONZE, SILVER, GOLD, SCALED, STREAM_IN, CHECKPOINTS, FIGURES, RESULTS, MIMARI]:
        p.mkdir(parents=True, exist_ok=True)
