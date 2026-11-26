# Veri Sözlüğü — Microsoft Azure Predictive Maintenance

> Otomatik üretildi: `python -m src.ogrenci1_veri_hazirlama.eda`. Kaynak: Kaggle `arnabbiswas1/microsoft-azure-predictive-maintenance`. Veri seti Microsoft tarafından **simüle edilmiş** (sentetik) bir senaryodur.

| Tablo | Sütun | Tip | Anlam / birim | Aralık / değerler |
|---|---|---|---|---|
| telemetry | datetime | zaman damgası | Ölçüm saati (saate yuvarlanmış) | 2015-01-01 06:00:00 → 2016-01-01 06:00:00 |
| telemetry | machineID | int | Makine kimliği | 1–100 |
| telemetry | volt | float | Elektriksel gerilim (akım/gerilim tarafı) (birim veri setinde belirtilmemiş) | min 97.3 · ort 170.8 · std 15.5 · max 255.1 |
| telemetry | rotate | float | Devir/dönüş hızı (birim veri setinde belirtilmemiş) | min 138.4 · ort 446.6 · std 52.7 · max 695.0 |
| telemetry | pressure | float | Basınç (birim veri setinde belirtilmemiş) | min 51.2 · ort 100.9 · std 11.0 · max 186.0 |
| telemetry | vibration | float | Titreşim (birim veri setinde belirtilmemiş) | min 14.9 · ort 40.4 · std 5.4 · max 76.8 |
| errors | errorID | kategori | Makineyi durdurmayan hata olayı | error1, error2, error3, error4, error5 (3,919 kayıt) |
| maint | comp | kategori | Bileşen değişimi (planlı + arıza sonrası) | comp1, comp2, comp3, comp4 (3,286 kayıt, 2014-06-01 → 2016-01-01) |
| failures | failure | kategori | Arıza nedeniyle bileşen değişimi | comp1, comp2, comp3, comp4 (761 kayıt) |
| machines | model | kategori | Makine modeli | model1, model2, model3, model4 |
| machines | age | int | Makine yaşı (yıl) | 0–20 |

**Not:** Hocanın listesindeki *sıcaklık* bu veri setinde yoktur; titreşim, basınç ve elektriksel ölçüm (volt) vardır. errors/maint/failures tabloları telemetri ile `(machineID, datetime)` üzerinden birleştirilir.
