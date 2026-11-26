# Akıllı Fabrika Sensör Verilerinde Arıza Analizi

**Büyük Veri Analitiği (BVA) 2026-2027 Güz · Doç. Dr. Ahmet Cevahir ÇINAR · Grup 2 · Proje 2**

**Hazırlayanlar:** Berkay Temür (233301014) · İlhan Eren İnan (233301048) — görev dağılımı §4'te.

> **Araştırma sorusu:** *Arıza tahmini için hangi veriler gerçekten değerlidir?*
> **Problem:** Çok sayıda endüstriyel sensörden gelen zaman serilerinden anormal çalışma ve arıza belirtilerinin tespiti.

Bu repodaki **her sayı** `reports/results/` altındaki, kodun ürettiği dosyalardan gelir. Ayrıntılı anlatım: [`reports/teknik_rapor.md`](reports/teknik_rapor.md).

---

## 1. Kısa cevap (araştırma sorusu)

| Soru | Bulgu (test: Ekim–Aralık 2015, M = 100 makine) | Kaynak |
|---|---|---|
| Hangi **veri kaynağı**? | Sadece sensör (ham+pencere) PR-AUC **0,227** → + hata logları **0,990** → + bakım **0,997** → + makine bilgisi **0,999**. Sensörsüz model bile **0,958**. | `ablation.csv` (A) |
| Hangi **sensör**? | Her sensör *kendi bileşeninin* habercisi: sensör çıkarılınca o bileşenin AP'si düşer — volt→comp1 **−%83**, rotate→comp2 **−%94**, pressure→comp3 **−%87**, vibration→comp4 **−%70**. | `ablation.csv` (B), Grafik 04, 07 |
| **Ham mı, zaman bağlamı mı?** | Ham sensör PR-AUC **0,062** · +3 saat pencere **0,116** · +24 saat pencere **0,219** · ikisi **0,227** → 24 saatlik bağlam en değerli. | `ablation.csv` (C) |
| **Daha çok veri?** | Sentetik kopyalarla 79K → 655K → 3,9M eğitim satırı: tam model PR-AUC 0,988 / 0,999 / 0,998 — **değişmedi**, eğitim süresi 5 → 18 → 87 sn. Kopyalar yeni bilgi getirmez. | `ablation.csv` (D) |
| **Daha temiz veri?** | Kirli veriyle tam model PR-AUC 0,990 (comp3 AP 0,87), temizlenince **0,998** (comp3 AP 0,98). | `ablation.csv` (E) |

**Neden hata logları bu kadar baskın?** Veri seti simüle edilmiştir ve hata kayıtlarının 1.002'si arızadan **tam 24 saat önce** üretilmiştir (`ariza_oncesi_zamanlama.json`); etiketimiz de 24 saatlik olduğu için hata logu sayısı etiketi neredeyse birebir verir. Sensör sapması ise arızadan 48–72 saat önce başlayıp sabit kalır, bu yüzden sensörler "24. saat" ile "48. saat"i ayıramaz. Bu bir **sınırlılıktır**; gerçek fabrikada doğrulanmalıdır.

## 2. Mimari

![Batch mimarisi](reports/mimari/batch_mimari.png)
![Streaming mimarisi](reports/mimari/streaming_mimari.png)

Mermaid kaynakları: [`batch_mimari.mmd`](reports/mimari/batch_mimari.mmd), [`streaming_mimari.mmd`](reports/mimari/streaming_mimari.mmd).

## 3. Veri

- **Kaynak:** Microsoft Azure Predictive Maintenance — Kaggle `arnabbiswas1/microsoft-azure-predictive-maintenance`. 5 tablo: telemetry (876.100 satır, 100 makine, saatlik, 2015), errors (3.919), maint (3.286), failures (761), machines (100).
- **Veri seti Microsoft tarafından simüle edilmiştir** (açık kaynaklı, gerçek fabrika verisi değildir). Sıcaklık sensörü yoktur.
- **Sentetik ölçekleme:** S = 12 makine (105.132 satır) · M = orijinal 100 makine (876.100) · L = 6 kopya, 600 makine (5.256.600). Kopyalarda sensörler %1 çarpımsal gürültü alır, arıza/hata/bakım kayıtları aynı ofsetle kopyalanır. **Kopyalar yeni arıza örüntüsü üretmez**; ölçekleme ölçeklenebilirlik testi içindir.
- Veri sözlüğü: [`reports/veri_sozlugu.md`](reports/veri_sozlugu.md).

## 4. Öğrenci katkıları (5 rol)

| Rol | Sorumlu | Klasör / dosyalar | Ne üretir | Ana çıktılar |
|---|---|---|---|---|
| **Öğrenci 1** — Veri hazırlama, EDA | Berkay Temür | `src/ogrenci1_veri_hazirlama/` `download.py` `bronze.py` `eda.py` `ariza_zamanlamasi.py` | İndirme + doğrulama, bronze Parquet, veri sözlüğü, EDA, arıza öncesi zamanlama | `veri_dogrulama.json`, `eda_bulgular.json`, `ariza_oncesi_zamanlama.json`, Grafik 01–04 |
| **Öğrenci 2** — Veri kalitesi | Berkay Temür | `src/ogrenci2_veri_kalitesi/` `inject_errors.py` `quality_checks.py` `clean_pipeline.py` | Kontrollü hata enjeksiyonu, kalite ölçümü, Spark temizleme pipeline'ı (silver) | `enjeksiyon_ozeti.json`, `kalite_raporu.json`, Grafik 09 |
| **Öğrenci 3** — Spark aggregation | Berkay Temür (ölçekleme, özellikler, aggregation'lar: `scale_data.py`, `features.py`, `aggregations.py`) · İlhan Eren İnan (benchmark'lar: `benchmark_formats.py`, `benchmark_engines.py`, `plots.py`) | `src/ogrenci3_spark_aggregation/` `scale_data.py` `features.py` `aggregations.py` `benchmark_formats.py` `benchmark_engines.py` `plots.py` | S/M/L ölçekleme, 58 özellik (window + join + broadcast), makine/zaman/sensör aggregation'ları + Spark SQL, CSV↔Parquet ve Pandas↔Spark benchmark'ları | `olcekleme_boyutlari.csv`, `benchmarks.csv` (B1–B4), `agg_*.csv`, `explain_ornekleri.txt`, Grafik 05–06 |
| **Öğrenci 4** — Model | İlhan Eren İnan | `src/ogrenci4_model/` `train.py` `evaluate.py` `ablation.py` | MLlib Random Forest + Logistic Regression, eşik seçimi, ablation A–E, prescriptive çıktılar | `model_sonuclari.csv`, `ablation.csv`, `esik_takasi.csv`, `ozellik_onemi.csv`, `riskli_makineler_*.csv`, Grafik 07, 07e, 08 |
| **Öğrenci 5** — Mimari | İlhan Eren İnan | `src/ogrenci5_mimari/` `batch/batch_pipeline.py` `streaming/{sensor_simulator,stream_job,measure_stream}.py` `diagrams.py` `plots.py`, `src/demo.py` | Uçtan uca batch (medallion) + Structured Streaming (watermark, stream-static join, checkpoint), süre/throughput/latency | `benchmarks.csv` (B7), `streaming.csv`, `batch_rapor_*.csv`, mimari şemalar, Grafik 10–11 |

## 5. Sonuç özeti

**Model (M, test Ekim–Aralık, eşik doğrulama döneminden seçildi)** — `model_sonuclari.csv`

| Model | PR-AUC | ROC-AUC | Eşik | Precision | Recall | F1 | Yakalanan arıza olayı | Eğitim |
|---|---|---|---|---|---|---|---|---|
| Rastgele model (referans) | 0,018 | – | – | – | – | – | – | – |
| Logistic Regression | 0,840 | 0,997 | 0,87 | 0,731 | 0,877 | 0,798 | 162 / 163 | 7,7 sn |
| **Random Forest** | **0,9985** | 1,000 | 0,56 | 0,992 | 0,995 | 0,993 | 163 / 163 | 15,7 sn |

**CSV vs Parquet (Spark, medyan sn)** — `benchmarks.csv`, `olcekleme_boyutlari.csv`

| Boyut | Disk CSV / Parquet (MB) | B1 okuma+agg | B2a tek sütun | B2b filtre |
|---|---|---|---|---|
| S (105K) | 9,1 / 3,5 | 0,34 / 0,24 | 0,12 / 0,11 | 0,11 / 0,10 |
| M (876K) | 76,4 / 28,9 | 0,51 / 0,39 | 0,18 / 0,14 | 0,15 / 0,13 |
| L (5,26M) | 488,3 / 173,4 | 1,64 / 0,55 | 0,64 / 0,19 | 0,50 / 0,18 |

**Pandas vs Spark (Parquet oku + makine×gün agg, medyan sn / tepe MB)** — `benchmarks.csv` (B3)

| Boyut | Pandas | Spark local[*] |
|---|---|---|
| S | 0,03 sn / 141 MB | 0,31 sn / 1.432 MB |
| M | 0,20 sn / 328 MB | 0,40 sn / 2.144 MB |
| L | 1,19 sn / 1.029 MB | **0,53 sn** / 2.715 MB |

**Batch uçtan uca (tek çalıştırma)** — `benchmarks.csv` (B7): S 68 sn · M 90 sn · L 348 sn (L: 15.116 satır/sn). En pahalı aşama silver (kalite pipeline'ı).

**Streaming (60 sn / hız, 1 sn tetik, dosya kaynağı)** — `streaming.csv` (B6)

| Hedef olay/sn | Gönderilen = işlenen | Ölçülen throughput | Gecikme p50 / p95 (medyan) | Mikro-batch süresi (medyan) | Alarm | Pencere state satırı |
|---|---|---|---|---|---|---|
| 100 | 6.000 | 100 olay/sn | 3,40 / 3,40 sn | 0,76 sn | 146 | 400 |
| 1.000 | 60.000 | 1.008 olay/sn | 3,26 / 3,26 sn | 0,72 sn | 1.192 | 400 |
| 10.000 | 600.000 | 10.073 olay/sn | 2,25 / 3,24 sn | 0,82 sn | 12.992 | 400 |

Üç hızda da gelen olayların tamamı işlendi (sistem doymadı). Gecikme olay hızıyla artmıyor; ~3 sn'lik gecikmeyi veri miktarı değil, mikro-batch döngüsünün sabit maliyeti (dosya listeleme, planlama, iki sorgunun aynı çekirdekleri paylaşması) belirliyor. Watermark sayesinde pencere state'i her hızda 400 satırda (100 makine × 4 açık pencere) sabit kaldı.

**Veri kalitesi** — `kalite_raporu.json`: enjekte edilen uç değer 6.173 / donmuş sensör 72 / eksik hücre 68.396 / tekrar 4.473 / eksik saat 41 / gürültülü makine 10 → hepsi yakalandı (recall 1,00); uç değerde precision 0,992 (orijinal veride 51 yanlış alarm).

## 6. Kurulum

Gereksinimler: **Python 3.12**, **Java 17** (Spark 4.x için 17 veya 21), git. Test edilen ortam: Windows 11, i7-13700H (14 çekirdek / 20 thread), 32 GB RAM, PySpark 4.3.0, Java 17.0.12.

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

**Windows'a özel:** Spark'ın diske yazabilmesi için `C:\hadoop\bin\winutils.exe` ve `hadoop.dll` gerekir
([kontext-tech/winutils](https://github.com/kontext-tech/winutils), hadoop-3.4.0-win10-x64). Yollar `config.yaml → env` içinde;
`spark_session.py` bunları sadece süreç içinde ayarlar. **Kaggle:** `~/.kaggle/access_token` (veya `kaggle.json`).
Proje derin bir klasördeyse `jupyter` kurulumu Windows'un 260 karakter yol sınırına takılabilir (kodun çalışması için jupyter gerekmez);
çözüm: projeyi kısa bir yola koymak veya Windows "Long Paths" ayarını açmak.

## 7. Çalıştırma sırası

```bash
python -m src.common.spark_session                          # ortam testi (Spark/Java sürümü, Parquet yazma)
# Öğrenci 1
python -m src.ogrenci1_veri_hazirlama.download              # indir + doğrula
python -m src.ogrenci1_veri_hazirlama.bronze                # CSV → bronze Parquet
python -m src.ogrenci1_veri_hazirlama.eda                   # EDA, veri sözlüğü, Grafik 01–04
python -m src.ogrenci1_veri_hazirlama.ariza_zamanlamasi     # sinyallerin arızaya göre zamanlaması
# Öğrenci 3
python -m src.ogrenci3_spark_aggregation.scale_data         # S/M/L × CSV/Parquet
python -m src.ogrenci3_spark_aggregation.features           # gold (G1–G5 + etiket) + B4
python -m src.ogrenci3_spark_aggregation.aggregations       # descriptive + Spark SQL
python -m src.ogrenci3_spark_aggregation.benchmark_formats  # B1, B2
python -m src.ogrenci3_spark_aggregation.benchmark_engines  # B3
python -m src.ogrenci3_spark_aggregation.plots              # Grafik 05–06
# Öğrenci 4
python -m src.ogrenci4_model.train M                        # ana model + prescriptive çıktılar
python -m src.ogrenci4_model.ablation                       # A–D (~15 dk)
# Öğrenci 2 (+ Ö4 deney E)
python -m src.ogrenci2_veri_kalitesi.inject_errors M
python -m src.ogrenci2_veri_kalitesi.clean_pipeline M
python -m src.ogrenci4_model.ablation E
# Öğrenci 5
python -m src.ogrenci5_mimari.batch.batch_pipeline S M L
python -m src.ogrenci5_mimari.streaming.measure_stream
python -m src.ogrenci5_mimari.diagrams
python -m src.ogrenci5_mimari.plots
```

Spark UI çalışma sırasında: `http://localhost:4040`.

### Demo (sunumda canlı gösterilen, ~1,5 dk)

```bash
python -m src.demo                 # ikisi birden
python -m src.demo model           # 1) gerçek bir arızadan önceki 48 saatte modelin risk skoru
python -m src.demo stream 30 1000  # 2) 30 sn, saniyede 1.000 olay: canlı streaming alarmı
```

Ön koşul: `features` (gold/M), `train M` (data/models/rf_M) ve `scale_data` adımları çalışmış olmalı.
Prova çalıştırması (`demo_ariza_oncesi_risk.csv`): test dönemindeki ilk arıza (makine 3, comp2, 2015-10-04 06:00) için risk
arızadan 48–25 saat önce 0,04–0,07, **tam 24 saat önce 1,00** (eşik 0,56) → ilk alarm 24 saat önce. Sıçramanın tam 24. saatte
olması simülasyondaki hata kodu izinden kaynaklanır (§1). Streaming: 30.000 olay gönderildi, 30.000 işlendi, 617 alarm (|z| > 3).

**Notebook'lar** (`notebooks/01_eda` … `05_mimari`, her rol için bir tane): hesaplama yapmaz, yukarıdaki scriptlerin
`reports/results/` ve `reports/figures/` çıktılarını okuyup anlatır; çıktılarıyla birlikte kaydedilmiştir.
Yeniden üretmek için: `python notebooks/_olustur.py` → `jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb`.

Birebir sürümler: `requirements-lock.txt` (`pip freeze`, test edilen ortam).

## 8. Sınırlılıklar

- Veri seti **simüle**; hata kayıtları arızadan tam 24 saat önce üretildiği için hata logu katkısı muhtemelen abartılıdır. Sensörler arası korelasyon ≈ 0 (gerçek makinelerde beklenmez).
- Sentetik ölçekleme yeni bilgi üretmez → D deneyi model kalitesi için değil, ölçeklenebilirlik için anlamlıdır.
- Tüm ölçümler **tek makinede local mode**'dadır; çok düğümlü kümede ağ/shuffle maliyetleri farklı olur.
- Model eğitim ve batch süreleri tek ölçümdür (B1–B4 ise 1 ısınma + 3 tekrar medyanıdır).
- Streaming dosya kaynağıyla yapılmıştır (Kafka yok); olay zamanı simülatörün gönderim anıdır.

## 9. Diğer teslimler

- Teknik rapor: [`reports/teknik_rapor.md`](reports/teknik_rapor.md)
- 10 çoktan seçmeli soru: [`sorular/proje_sorulari.md`](sorular/proje_sorulari.md)
- Demo: [`src/demo.py`](src/demo.py) (§7 "Demo")

**Yapay zekâ kullanımı:** Geliştirme ve yazım sürecinde yardımcı araç olarak ÜYZ (Claude) kullanılmıştır. Rapordaki, README'deki
ve sunumdaki tüm sayılar kodun gerçekten çalıştırılmasıyla üretilmiş `reports/results/` dosyalarından alınmış ve doğrulanmıştır.

## 10. Hocanın zorunlu şartları → kanıt

| Şart | Karşılandığı yer |
|---|---|
| Gerçek / açık kaynaklı veri, sentetik ölçekleme açıkça belirtilmiş | Azure PdM (Kaggle) — `veri_dogrulama.json`; ölçekleme: `scale_data.py`, `olcekleme_boyutlari.csv`, §3 ve §8 |
| En az 3 veri büyüklüğü | S 105K · M 876K · L 5,26M telemetri satırı — `olcekleme_boyutlari.csv` |
| Ölçeklenebilir teknoloji | PySpark 4.3.0 (local mode) — `src/common/spark_session.py`, tüm `src/` |
| En az 2 format | CSV vs Parquet — `benchmark_formats.py`, `benchmarks.csv` (B1, B2), Grafik 05 |
| İleri analitik işlem | window + join + aggregation + Spark SQL (`features.py`, `aggregations.py`), MLlib (`train.py`), Structured Streaming (`stream_job.py`) |
| Performans ölçümü | süre / disk / bellek / throughput / latency — `benchmarks.csv` (B1–B4, B7), `streaming.csv` |
| Görselleştirme | `reports/figures/` 01–11 + 07e, `reports/mimari/*.png` |
| "Neden böyle oldu" yorumu | §1, §5 ve `reports/teknik_rapor.md` |
| Git + README + requirements | bu repo, `README.md`, `requirements.txt`, `requirements-lock.txt` |
| Kod / notebook | `src/ogrenci1…5_*`, `notebooks/01…05` |
| Veri kaynağı | §3 |
| Mimari şema | `reports/mimari/batch_mimari.*`, `streaming_mimari.*` |
| Kısa teknik rapor | `reports/teknik_rapor.md` |
| Her öğrencinin katkısı ayrı | §4 tablo (rol → sorumlu kişi → dosyalar); her rolün ayrı klasörü ve ayrı notebook'u |
| Demo | `src/demo.py`, §7 "Demo" |
| 10 adet 5 seçenekli soru | `sorular/proje_sorulari.md` |
