"""Benchmark yardımcıları.

Kural: 1 ısınma + N ölçüm → medyan. Spark'ta ölçülen fonksiyon mutlaka bir action
(count, write.format("noop"), collect küçük sonuç) ile bitmeli; yoksa lazy evaluation
yüzünden hiçbir şey çalışmaz ve süre ~0 çıkar.
"""
import csv
import gc
import os
import threading
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

from src.common.paths import RESULTS, load_config

FIELDS = ["deney", "boyut", "satir_sayisi", "format", "motor", "islem", "tekrar",
          "sure_sn", "sure_min", "sure_max", "bellek_mb", "disk_mb", "tarih",
          "cpu", "ram_gb", "os", "python", "spark", "java"]


def hardware_info(spark=None) -> dict:
    info = {
        "cpu": f"{platform.processor() or platform.machine()} ({psutil.cpu_count(logical=False)}c/{psutil.cpu_count()}t)",
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "spark": "", "java": "",
    }
    if spark is not None:
        info["spark"] = spark.version
        info["java"] = spark.sparkContext._jvm.java.lang.System.getProperty("java.version")
    return info


def rss_mb() -> float:
    """Bu Python sürecinin ve alt süreçlerinin (Spark JVM dahil) toplam RSS'i (MB)."""
    p = psutil.Process(os.getpid())
    total = p.memory_info().rss
    for c in p.children(recursive=True):
        try:
            total += c.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / 1024**2


def dir_size_mb(path) -> float:
    path = Path(path)
    if path.is_file():
        return path.stat().st_size / 1024**2
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.name.endswith(".crc")) / 1024**2


class PeakMemory:
    """Arka planda her 50 ms'de RSS örnekler; işlem SÜRESİNCE görülen tepe belleği tutar."""

    def __init__(self, interval=0.05):
        self.interval, self.peak, self._stop = interval, 0.0, threading.Event()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_mb())
            self._stop.wait(self.interval)

    def __enter__(self):
        self.peak = rss_mb()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, rss_mb())


def measure(fn, warmup=None, repeats=None, spark=None):
    """fn'i ısınma + tekrar ile çalıştırır. (medyan, min, max, tepe_bellek_mb, son_dönüş) döndürür."""
    cfg = load_config()["benchmark"]
    warmup = cfg["warmup"] if warmup is None else warmup
    repeats = cfg["repeats"] if repeats is None else repeats
    for _ in range(warmup):
        fn()
    times, peak, result = [], 0.0, None
    for _ in range(repeats):
        if spark is not None:
            spark.catalog.clearCache()
        gc.collect()
        with PeakMemory() as pm:
            t0 = time.perf_counter()
            result = fn()
            times.append(time.perf_counter() - t0)
        peak = max(peak, pm.peak)
    return statistics.median(times), min(times), max(times), peak, result


def log_result(row: dict, file="benchmarks.csv", spark=None) -> None:
    """Bir ölçüm satırını reports/results/<file> dosyasına ekler (donanım bilgisiyle)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / file
    full = {k: "" for k in FIELDS}
    full.update(hardware_info(spark))
    full["tarih"] = datetime.now().isoformat(timespec="seconds")
    full.update(row)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(full)
