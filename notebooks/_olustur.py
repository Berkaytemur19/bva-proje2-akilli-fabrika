"""notebooks/ altındaki 5 rol notebook'unu üretir.

Notebook'lar hesaplama yapmaz; `src/` scriptlerinin ürettiği `reports/results/` ve
`reports/figures/` dosyalarını okuyup anlatır. Yeniden üretmek için:
    python notebooks/_olustur.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
"""
from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parent

ORTAK = '''import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display, Markdown

# Proje kökünü bul (config.yaml'ın olduğu klasör)
ROOT = Path.cwd()
while not (ROOT / "config.yaml").exists():
    ROOT = ROOT.parent
RES, FIG, MIM = ROOT / "reports/results", ROOT / "reports/figures", ROOT / "reports/mimari"
pd.set_option("display.width", 200, "display.max_columns", 30)

def oku_json(ad):
    return json.loads((RES / ad).read_text(encoding="utf-8"))

def grafik(ad, genislik=900):
    display(Image(filename=str(FIG / ad), width=genislik))'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def kaydet(ad, hucreler):
    nb = nbf.v4.new_notebook()
    nb.cells = hucreler
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB_DIR / ad)
    print("yazıldı:", ad)


# ---------------------------------------------------------------- Öğrenci 1
kaydet("01_eda.ipynb", [
    md("""
# Öğrenci 1 — Veri hazırlama ve keşifsel analiz (EDA)

**Kod:** `src/ogrenci1_veri_hazirlama/` → `download.py`, `bronze.py`, `eda.py`, `ariza_zamanlamasi.py`

Bu notebook hesaplama yapmaz; scriptlerin `reports/results/` altına yazdığı sonuçları okuyup yorumlar.
Yeniden üretmek için:
```
python -m src.ogrenci1_veri_hazirlama.download
python -m src.ogrenci1_veri_hazirlama.bronze
python -m src.ogrenci1_veri_hazirlama.eda
python -m src.ogrenci1_veri_hazirlama.ariza_zamanlamasi
```
"""),
    code(ORTAK),
    md("## 1. Veri doğrulama\nİndirilen 5 tablonun satır sayısı, şeması, eksik/tekrar kontrolü (`veri_dogrulama.json`)."),
    code('''v = oku_json("veri_dogrulama.json")
print("Kaynak:", v["kaynak"])
pd.DataFrame(v["tablolar"]).T.drop(columns=["sutunlar"], errors="ignore")'''),
    md("## 2. Sensör özeti ve etiket dengesi\n"
       "`failure_24h` = makinede sonraki 24 saatte arıza var mı. Pozitif oran çok düşük → "
       "**sınıf dengesizliği**; bu yüzden modelde accuracy yerine PR-AUC kullanılır."),
    code('''e = oku_json("eda_bulgular.json")
print(f"Telemetri satırı: {e['telemetri_satir']:,}")
print(f"failure_24h pozitif: {e['pozitif_satir_failure_24h']:,} satır  (oran %{100*e['pozitif_oran_failure_24h']:.3f})")
pd.DataFrame(e["sensor_ozet"]).T'''),
    code('''# Dosyadaki diğer bulgular (arıza öncesi sapma, hata kodu lift'i, makine başına arıza ...)
for k in e:
    if k not in ("telemetri_satir", "pozitif_oran_failure_24h", "pozitif_satir_failure_24h", "sensor_ozet"):
        print(f"--- {k}"); print(json.dumps(e[k], ensure_ascii=False, indent=1)[:1200])'''),
    md("## 3. Arıza öncesi sensör davranışı\n"
       "Her bileşen arızasından önce **tek bir sensör** belirgin sapıyor (comp1↔volt, comp2↔rotate, "
       "comp3↔pressure, comp4↔vibration); diğer hücreler sıfıra yakın. Bu, Öğrenci 4'ün B ablation "
       "deneyinde (sensör çıkarma) doğrulanıyor."),
    code('grafik("01_ariza_oncesi_sensorler.png")'),
    code('grafik("04_ariza_oncesi_sapma_isi_haritasi.png", 700)'),
    code('grafik("02_sensor_dagilim_korelasyon.png")'),
    code('grafik("03_ariza_dagilimlari.png")'),
    md("## 4. Sinyallerin arızaya göre zamanlaması\n"
       "Hata kayıtlarının arızaya ne kadar kala düştüğü. Büyük bir kümenin **tam 24 saat önce** olması "
       "veri setinin simüle olduğunun izidir ve hata loglarının modelde neden bu kadar baskın olduğunu açıklar."),
    code('''z = oku_json("ariza_oncesi_zamanlama.json")
print("Tam 24 saat önce düşen hata kaydı:", z["tam_24_saat_once_hata_sayisi"], "/", z["toplam_hata_kaydi"])
print("Önceki 24 saatte en az bir hata olan arıza olayı:",
      z["onceki_24s_en_az_bir_hata_olan_ariza_olayi"], "/", z["toplam_ariza_olayi_(makine,saat)"])
pd.Series(z["hata_sonraki_arizaya_kalan_saat_dagilimi"], name="hata kaydı").to_frame()'''),
    md("**Veri sözlüğü:** `reports/veri_sozlugu.md`"),
])

# ---------------------------------------------------------------- Öğrenci 2
kaydet("02_veri_kalitesi.ipynb", [
    md("""
# Öğrenci 2 — Veri kalitesi pipeline'ı

**Kod:** `src/ogrenci2_veri_kalitesi/` → `inject_errors.py` (kontrollü hata enjeksiyonu),
`quality_checks.py` (kalite ölçümleri), `clean_pipeline.py` (Spark temizleme → silver)

Orijinal veri temiz olduğu için pipeline'ı sınamak amacıyla **bilinen** hatalar enjekte edildi
(uç değer, donmuş sensör, eksik hücre, tekrar satır, eksik saat, gürültülü makine). Hataların yeri
bilindiği için tespitin precision/recall'u ölçülebiliyor.
```
python -m src.ogrenci2_veri_kalitesi.inject_errors M
python -m src.ogrenci2_veri_kalitesi.clean_pipeline M
python -m src.ogrenci4_model.ablation E      # kalitenin modele etkisi
```
"""),
    code(ORTAK),
    md("## 1. Enjekte edilen hatalar (`enjeksiyon_ozeti.json`)"),
    code('''inj = oku_json("enjeksiyon_ozeti.json")
print(json.dumps(inj, ensure_ascii=False, indent=1))'''),
    md("## 2. Önce / sonra kalite ölçümleri (`kalite_raporu.json`)\n"
       "`once`: orijinal ve kirli veride ölçülen sorunlar. Orijinal verideki robust-z uç değerleri "
       "gerçek hata değil, dağılımın kuyruğu → uç değer tespitinde precision'ın 1'in biraz altında kalmasının sebebi."),
    code('''k = oku_json("kalite_raporu.json")
pd.DataFrame(k["once"]).set_index("veri")'''),
    code('''for anahtar in k:
    if anahtar != "once":
        print(f"--- {anahtar}")
        deger = k[anahtar]
        display(pd.DataFrame(deger) if isinstance(deger, list) else pd.json_normalize(deger).T)'''),
    code('grafik("09_veri_kalitesi.png")'),
    md("## 3. Kalite modele ne kazandırıyor? (Ablation E)"),
    code('''ab = pd.read_csv(RES / "ablation.csv")
ab[ab.deney.str.startswith("E")][["ad", "pr_auc", "ap_comp1", "ap_comp2", "ap_comp3", "ap_comp4"]]'''),
    code('grafik("07e_kalite_etkisi.png", 700)'),
])

# ---------------------------------------------------------------- Öğrenci 3
kaydet("03_spark_aggregation.ipynb", [
    md("""
# Öğrenci 3 — Spark ile büyük ölçekli aggregation ve benchmark

**Kod:** `src/ogrenci3_spark_aggregation/` → `scale_data.py` (S/M/L sentetik ölçekleme), `features.py`
(window + join ile 58 özellik ve etiket), `aggregations.py` (makine/zaman/sensör + Spark SQL),
`benchmark_formats.py` (CSV vs Parquet), `benchmark_engines.py` (Pandas vs Spark), `plots.py`

Benchmark disiplini: 1 ısınma + 3 ölçüm, **medyan**; Spark lazy olduğu için süre bir action
(`write.format("noop")` / `count()`) ile ölçülür.
"""),
    code(ORTAK),
    md("## 1. Üç veri büyüklüğü (`olcekleme_boyutlari.csv`)\n"
       "S = makine alt kümesi, M = orijinal, L = sentetik kopyalar (sensörlere %1 gürültü, etiketler aynı ofsetle)."),
    code('''ol = pd.read_csv(RES / "olcekleme_boyutlari.csv")
ol[ol.tablo == "telemetry"]'''),
    md("## 2. Benchmark sonuçları (`benchmarks.csv`)"),
    code('''b = pd.read_csv(RES / "benchmarks.csv")
print("Donanım:", b.cpu.iloc[0], "|", b.ram_gb.iloc[0], "GB |", b.os.iloc[0],
      "| Spark", b.spark.iloc[0], "| Java", b.java.iloc[0])
b[b.deney.str.match("B[124]")].pivot_table(index=["deney", "boyut"], columns="format",
                                           values="sure_sn").round(3)'''),
    md("**Neden Parquet hızlı?** Sütun bazlı saklama (column pruning: sadece gereken sütun okunur), "
       "sıkıştırma (daha az disk), şema dosyada (tip çıkarımı yok), row-group istatistikleri ile filtre "
       "atlama (predicate pushdown). Fark veri büyüdükçe açılıyor."),
    code('grafik("05_csv_vs_parquet.png")'),
    code('''b[b.deney == "B3_motor"].pivot_table(index="boyut", columns="motor",
                                     values=["sure_sn", "bellek_mb"]).round(2)'''),
    md("**Pandas vs Spark:** küçük veride Pandas hızlı (Spark'ın JVM/planlama sabit maliyeti var); "
       "veri büyüdükçe Spark'ın paralelliği öne geçiyor. Spark'ın bellek ölçümü JVM'i de içeriyor."),
    code('grafik("06_pandas_vs_spark.png")'),
    md("## 3. Spark'ın fiziksel planı (`explain_ornekleri.txt`)\nPushedFilters satırı predicate pushdown'ın kanıtı."),
    code('print((RES / "explain_ornekleri.txt").read_text(encoding="utf-8"))'),
    md("## 4. Descriptive aggregation'lar"),
    code('pd.read_csv(RES / "agg_ariza_oncesi_48s.csv")'),
    code('pd.read_csv(RES / "agg_model_yas.csv")'),
    code('pd.read_csv(RES / "agg_saat_profili.csv").head(8)'),
])

# ---------------------------------------------------------------- Öğrenci 4
kaydet("04_model.ipynb", [
    md("""
# Öğrenci 4 — Arıza tahmin modeli ve araştırma sorusu

**Kod:** `src/ogrenci4_model/` → `train.py` (MLlib Random Forest + Logistic Regression),
`evaluate.py` (PR-AUC, eşik seçimi, olay bazlı recall), `ablation.py` (deneyler A–E)

- **Etiket:** `failure_24h` — sonraki 24 saatte arıza var mı.
- **Ayırma:** zamana göre (Ocak–Eylül eğitim, Ekim–Aralık test) → veri sızıntısı yok.
- **Metrik:** sınıf dengesiz olduğu için **PR-AUC**, precision, recall, F1. Rastgele modelin PR-AUC'si = pozitif oran.
"""),
    code(ORTAK),
    md("## 1. Model sonuçları (`model_sonuclari.csv`)"),
    code('''m = pd.read_csv(RES / "model_sonuclari.csv")
m[["model", "rastgele_model_pr_auc", "pr_auc", "roc_auc", "esik", "precision", "recall", "f1",
   "accuracy", "yakalanan_olay", "test_ariza_olayi", "egitim_sn"]]'''),
    md("Accuracy'nin neden yanıltıcı olduğuna dikkat: her şeye \"arıza yok\" diyen model de çok yüksek accuracy alırdı."),
    code('grafik("08_pr_egrisi_confusion_onem.png")'),
    md("## 2. Eşik takası (`esik_takasi.csv`)\nEşik düştükçe recall artar, yanlış alarm artar — fabrika için seçim bir iş kararıdır."),
    code('pd.read_csv(RES / "esik_takasi.csv")'),
    md("## 3. Araştırma sorusu: hangi veriler değerli? (`ablation.csv`)\n"
       "- **A** veri kaynakları kümülatif ekleniyor · **B** her sensör çıkarılıyor (bileşen bazlı AP) · "
       "**C** ham vs zaman penceresi · **D** veri miktarı (S/M/L) · **E** veri kalitesi"),
    code('''ab = pd.read_csv(RES / "ablation.csv")
for d in sorted(ab.deney.str[0].unique()):
    display(Markdown(f"**Deney {d}**"))
    display(ab[ab.deney.str.startswith(d)].dropna(axis=1, how="all"))'''),
    code('grafik("07_ablation.png")'),
    md("**Yorum:** Sensörler tek başına zayıf, hata logları eklenince sıçrama var. Sebep Öğrenci 1'in zamanlama "
       "analizinde: hata kayıtlarının büyük kısmı arızadan tam 24 saat önce üretilmiş (simülasyon izi). "
       "Sensör bazında ise her sensör kendi bileşeninin habercisi. Kopyalarla veri büyütmek kaliteyi artırmıyor "
       "(yeni bilgi yok), sadece süreyi artırıyor. Bu bir **sınırlılıktır**; gerçek fabrikada doğrulanmalıdır."),
    md("## 4. Özellik önemi ve prescriptive çıktı"),
    code('pd.read_csv(RES / "ozellik_onemi.csv").head(15)'),
    code('''# Belirli bir gün için en riskli makineler (bakım ekibine öneri listesi)
f = sorted(RES.glob("riskli_makineler_*.csv"))[0]
print(f.name); pd.read_csv(f).head(10)'''),
])

# ---------------------------------------------------------------- Öğrenci 5
kaydet("05_mimari.ipynb", [
    md("""
# Öğrenci 5 — Batch ve gerçek zamanlı (streaming) mimari

**Kod:** `src/ogrenci5_mimari/` → `batch/batch_pipeline.py` (bronze → silver → gold → skor → rapor),
`streaming/sensor_simulator.py` + `stream_job.py` + `measure_stream.py` (Spark Structured Streaming),
`diagrams.py`, `plots.py`
```
python -m src.ogrenci5_mimari.batch.batch_pipeline S M L
python -m src.ogrenci5_mimari.streaming.measure_stream
```
"""),
    code(ORTAK),
    md("## 1. Batch mimarisi (medallion)"),
    code('display(Image(filename=str(MIM / "batch_mimari.png"), width=900))'),
    code('''b = pd.read_csv(RES / "benchmarks.csv")
b7 = b[b.deney == "B7_batch"].pivot_table(index="islem", columns="boyut", values="sure_sn", sort=False)
b7[[c for c in ["S", "M", "L"] if c in b7.columns]]'''),
    md("Silver aşaması (kalite pipeline'ı) en pahalı aşama: çok sayıda window/groupBy → shuffle."),
    code('grafik("11_batch_asamalari.png")'),
    code('''# Batch çıktısı: makine bazında risk raporu
pd.read_csv(RES / "batch_rapor_M.csv").head(10)'''),
    md("## 2. Streaming mimarisi\n"
       "Simülatör saniyede N olay üretip dosya bırakır; Structured Streaming bunları mikro-batch'lerle okur, "
       "makine bilgisiyle **stream-static join** yapar, **watermark**'lı pencerelerle özet çıkarır ve eşik aşınca alarm üretir. "
       "Checkpoint sayesinde iş yarıda kesilse kaldığı yerden devam eder."),
    code('display(Image(filename=str(MIM / "streaming_mimari.png"), width=900))'),
    code('''s = pd.read_csv(RES / "streaming.csv")
s[["olay_hizi_hedef", "gonderilen", "islenen", "throughput_olay_sn", "gecikme_p50_sn_medyan",
   "gecikme_p95_sn_medyan", "batch_suresi_sn_medyan", "alarm", "pencere_state_satir"]]'''),
    md("**Yorum:** Her hızda gönderilen = işlenen (sistem doymadı). Gecikme olay hızıyla artmıyor; "
       "mikro-batch döngüsünün sabit maliyeti belirliyor. Watermark eski pencereleri attığı için state sabit kalıyor."),
    code('grafik("10_streaming.png")'),
])
