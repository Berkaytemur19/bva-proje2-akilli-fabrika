"""Öğrenci 5b — Sensör simülatörü: test dönemi telemetrisini "canlıymış gibi" yeniden oynatır.

Her saniye R olay, JSON-lines dosyası olarak stream_in klasörüne yazılır. Atomik yazım: önce gizli
geçici ada yazılır, sonra rename edilir → Spark yarım yazılmış dosya görmez.
Her olay: machineID, 4 sensör, orig_datetime (verideki zaman), event_time (olay anı), sent_at (epoch sn).

Çalıştır (tek başına):  python -m src.ogrenci5_mimari.streaming.sensor_simulator 1000 30
"""
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone

import pandas as pd

from src.common.paths import SCALED, STREAM_IN, load_config


def load_events():
    cfg = load_config()
    df = pd.read_parquet(SCALED / "M" / "parquet" / "telemetry")
    df = df[df.datetime >= pd.Timestamp(cfg["split"]["test_start"])].sort_values(["datetime", "machineID"])
    df["orig_datetime"] = df.datetime.dt.strftime("%Y-%m-%d %H:%M:%S")
    return df[["machineID", "volt", "rotate", "pressure", "vibration", "orig_datetime"]].to_dict("records")


class Simulator(threading.Thread):
    def __init__(self, rate: int, seconds: int, out_dir=STREAM_IN, events=None):
        super().__init__(daemon=True)
        self.rate, self.seconds, self.out = rate, seconds, out_dir
        self.events = events or load_events()
        self.sent = 0
        self.stop_flag = threading.Event()

    def run(self):
        os.makedirs(self.out, exist_ok=True)
        i, n = 0, len(self.events)
        t_start = time.time()
        for sec in range(self.seconds):
            if self.stop_flag.is_set():
                break
            target = t_start + sec + 1
            lines = []
            now = time.time()
            iso = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            for _ in range(self.rate):
                e = dict(self.events[i % n]); i += 1
                e["event_time"], e["sent_at"] = iso, now
                lines.append(json.dumps(e))
            tmp = os.path.join(self.out, f".tmp_{sec:06d}.json")
            with open(tmp, "w") as f:
                f.write("\n".join(lines))
            os.replace(tmp, os.path.join(self.out, f"batch_{sec:06d}.json"))
            self.sent += self.rate
            time.sleep(max(0.0, target - time.time()))


if __name__ == "__main__":
    rate, secs = int(sys.argv[1]), int(sys.argv[2])
    s = Simulator(rate, secs)
    s.start(); s.join()
    print(f"{s.sent:,} olay yazıldı → {STREAM_IN}")
