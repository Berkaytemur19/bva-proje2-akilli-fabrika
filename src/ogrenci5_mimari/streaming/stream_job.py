"""Öğrenci 5b — Spark Structured Streaming işi (dosya kaynağı).

İki sorgu aynı akıştan beslenir:
  Q1 "alarm" (stateless + stream-static join): her olay, batch'te hesaplanmış makine normal profili
     (eğitim dönemi ortalama/std) ile birleştirilir → |z| > eşik ise alarm. foreachBatch içinde
     uçtan uca gecikme ölçülür: (mikro-batch yazımı bitti) − sent_at.
  Q2 "pencere" (stateful): event_time üzerinde 1 dk pencere / 30 sn kayma, makine bazında ortalamalar.
     Watermark 2 dk → 2 dakikadan geç gelen olaylar atılır, eski pencerelerin state'i silinir.

Kavramlar:
  micro-batch : Spark akışı küçük partiler halinde işler (burada her 1 sn'de bir tetik).
  watermark   : "Bu zamandan eski olay artık gelmez" varsayımı → state sınırsız büyümez.
  checkpoint  : Sorgunun ilerlemesi diske yazılır → çökünce kaldığı yerden devam (hata toleransı).
"""
import time

from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType, TimestampType

from src.common.paths import SCALED

SCHEMA = StructType([
    StructField("machineID", IntegerType()), StructField("volt", DoubleType()),
    StructField("rotate", DoubleType()), StructField("pressure", DoubleType()),
    StructField("vibration", DoubleType()), StructField("orig_datetime", StringType()),
    StructField("event_time", TimestampType()), StructField("sent_at", DoubleType()),
])
Z_ALARM = 3.0


def machine_baseline(spark, cfg):
    """Statik tablo: eğitim dönemindeki makine bazında sensör ortalaması/std (batch katmanından)."""
    sensors = cfg["dataset"]["sensors"]
    tel = spark.read.parquet(str(SCALED / "M" / "parquet" / "telemetry"))
    tel = tel.filter(F.col("datetime") <= cfg["split"]["train_end"])
    aggs = [f(s).alias(f"{s}_{n}") for s in sensors for n, f in (("mu", F.avg), ("sd", F.stddev))]
    return tel.groupBy("machineID").agg(*aggs).cache()


def start_queries(spark, cfg, in_dir, out_dir, ckpt_dir, stats: list, trigger="1 second"):
    sensors = cfg["dataset"]["sensors"]
    sc = cfg["streaming"]
    base = machine_baseline(spark, cfg)
    base.count()
    raw = spark.readStream.schema(SCHEMA).option("maxFilesPerTrigger", 20).json(str(in_dir))

    def process(batch, batch_id):
        t0 = time.time()
        j = batch.join(F.broadcast(base), "machineID")
        for s in sensors:
            j = j.withColumn(f"z_{s}", (F.col(s) - F.col(f"{s}_mu")) / F.col(f"{s}_sd"))
        j = j.withColumn("alarm", F.greatest(*[F.abs(F.col(f"z_{s}")) for s in sensors]) > Z_ALARM).cache()
        agg = j.agg(F.count("*").alias("n"), F.sum(F.col("alarm").cast("int")).alias("alarms"),
                    F.percentile_approx("sent_at", [0.5, 0.05], 10000).alias("q")).first()
        if agg["n"]:
            (j.filter("alarm").select("machineID", "event_time", "orig_datetime", *[f"z_{s}" for s in sensors])
             .write.mode("append").parquet(str(out_dir / "alarms")))
        t_end = time.time()
        j.unpersist()
        if agg["n"]:
            stats.append({"batch_id": batch_id, "n": agg["n"], "alarms": agg["alarms"], "t_start": t0, "t_end": t_end,
                          "latency_p50": t_end - agg["q"][0], "latency_p95": t_end - agg["q"][1]})

    q1 = (raw.writeStream.foreachBatch(process).trigger(processingTime=trigger)
          .option("checkpointLocation", str(ckpt_dir / "alarm")).queryName("alarm").start())
    win = (raw.withWatermark("event_time", sc["watermark"])
           .groupBy(F.window("event_time", sc["window"], sc["slide"]), "machineID")
           .agg(F.count("*").alias("olay"), *[F.avg(s).alias(f"{s}_avg") for s in sensors]))
    q2 = (win.writeStream.outputMode("update").format("memory").queryName("pencere_ozetleri")
          .trigger(processingTime=trigger).option("checkpointLocation", str(ckpt_dir / "window")).start())
    return q1, q2
