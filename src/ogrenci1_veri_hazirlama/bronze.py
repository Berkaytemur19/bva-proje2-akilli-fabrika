"""Öğrenci 1 — Ham CSV → Bronze Parquet (şema açıkça tanımlı, veri değiştirilmez).

Çalıştır:  python -m src.ogrenci1_veri_hazirlama.bronze
"""
from src.common.io import read_csv, write_parquet
from src.common.paths import BRONZE, RAW, ensure_dirs
from src.common.spark_session import get_spark

TABLES = ["telemetry", "errors", "maint", "failures", "machines"]


def main():
    ensure_dirs()
    spark = get_spark("bronze")
    for t in TABLES:
        df = read_csv(spark, RAW / f"PdM_{t}.csv", t)
        # Şema uyuşmazlığı varsa Spark değeri null yapar → null sayısı ile kontrol
        n, n_null_key = df.count(), df.filter(df["machineID"].isNull()).count()
        write_parquet(df.coalesce(1) if t != "telemetry" else df, BRONZE / t)
        print(f"bronze/{t:10s} satır={n:>8,}  machineID null={n_null_key}")
    spark.stop()


if __name__ == "__main__":
    main()
