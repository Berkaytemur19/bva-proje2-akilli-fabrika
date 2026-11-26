# Teknik Rapor — Akıllı Fabrika Sensör Verilerinde Arıza Analizi

**Ders:** Büyük Veri Analitiği, 2026-2027 Güz · **Öğretim üyesi:** Doç. Dr. Ahmet Cevahir ÇINAR · **Grup 2, Proje 2**

**Hazırlayanlar:** Berkay Temür (233301014) — Öğrenci 1, Öğrenci 2, Öğrenci 3 (ölçekleme, özellikler, aggregation) ·
İlhan Eren İnan (233301048) — Öğrenci 3 (benchmark'lar), Öğrenci 4, Öğrenci 5

> Bu rapordaki her sayı `reports/results/` altındaki, kodun ürettiği dosyalardan alınmıştır; parantez içinde kaynak dosya belirtilmiştir.
> Grafikler `reports/figures/` altındadır.

---

## 1. Giriş

Akıllı fabrikalarda yüzlerce makine, her biri birden fazla sensörle, sürekli zaman serisi üretir. Plansız arıza duruşları
üretim kaybı ve yüksek bakım maliyeti demektir; bu yüzden arızanın **önceden** tahmin edilmesi (predictive maintenance)
büyük veri analitiğinin tipik bir uygulamasıdır.

**Problem:** Çok sayıda endüstriyel sensörden gelen zaman serilerinden anormal çalışma ve arıza belirtilerinin tespiti.
**Araştırma sorusu:** *Arıza tahmini için hangi veriler gerçekten değerlidir?*

Soruyu dört alt soruya böldük ve her birini kontrollü bir deneyle (ablation) cevapladık:

| Alt soru | Deney |
|---|---|
| S1. Hangi **veri kaynağı** değerli (sensör / hata logu / bakım / makine bilgisi)? | A — kümülatif özellik grupları |
| S2. Hangi **sensör** değerli? | B — drop-one-sensor, bileşen bazlı |
| S3. **Ham değer mi, zaman bağlamı mı?** | C — pencere boyutu |
| S4. **Daha çok / daha temiz veri** daha iyi mi? | D — veri boyutu, E — veri kalitesi |

**Büyük veri niteliği (7V üzerinden):** *Volume* — 100 makine × 4 sensör × 8.761 saat ≈ 3,5 milyon ölçüm/yıl yalnızca saatlik
veride; saniyelik örneklemede 3.600 katı. *Velocity* — sensör akışı sürekli, gerçek zamanlı alarm ihtiyacı (Bölüm 6.6).
*Variety* — sayısal zaman serisi + olay logları + bakım kayıtları + meta veri, `join` ile birleşir. *Veracity* — sensörler
eksik/gürültülü/imkânsız değer üretir (Bölüm 6.2). *Value* — plansız duruşun önlenmesi (prescriptive çıktılar, Bölüm 6.4).

**Analitik türleri (Grup 2 konusu) ile bağlantı:** Descriptive (Ö3 aggregation'ları: *ne oldu?*), Diagnostic (Ö1/Ö2: arıza
öncesi sensör ve hata davranışı, *neden oldu?*), Predictive (Ö4: 24 saat içinde arıza, *ne olacak?*), Prescriptive (Ö4/Ö5:
eşik takası, riskli makine listesi, streaming alarmı, *ne yapmalıyız?*).

## 2. Veri

**Kaynak:** Microsoft Azure Predictive Maintenance veri seti (Kaggle: `arnabbiswas1/microsoft-azure-predictive-maintenance`).
Veri seti Microsoft tarafından **simüle edilmiştir**; hocanın "gerçek veya açık kaynaklı veri" şartını *açık kaynaklı* olarak karşılar.

| Tablo | Satır | Açıklama |
|---|---|---|
| telemetry | 876.100 | 100 makine, saatlik, 2015-01-01 06:00 → 2016-01-01 06:00; volt, rotate, pressure, vibration |
| errors | 3.919 | Makineyi durdurmayan hata olayları (error1–5) |
| maint | 3.286 | Bileşen değişimleri (2014-06-01'den itibaren) |
| failures | 761 | Arıza nedeniyle bileşen değişimi (comp1–4), 98 makinede |
| machines | 100 | model (model1–4), yaş 0–20 |

(`veri_dogrulama.json`) Hiçbir tabloda eksik hücre yoktur. Sıcaklık sensörü bulunmaz; titreşim, basınç ve elektriksel ölçüm (volt) vardır.
Veri sözlüğü: `reports/veri_sozlugu.md`.

**Hedef değişken:** `failure_24h = 1` ⇔ aynı makinede (t, t+24 saat] aralığında arıza var. Tüm veride pozitif oranı
**%1,96** (17.184 satır; `eda_bulgular.json`) → ciddi sınıf dengesizliği.

**Sentetik ölçekleme** (hocanın "en az 3 veri büyüklüğü" şartı; `olcekleme_boyutlari.csv`):

| Boyut | Yöntem | Telemetri satırı | CSV | Parquet |
|---|---|---|---|---|
| S | Orijinalden ilk 12 makine (tüm yıl) | 105.132 | 9,1 MB | 3,49 MB |
| M | Orijinal 100 makine | 876.100 | 76,4 MB | 28,9 MB |
| L | 6 kopya → 600 makine (yeni id = id + k·100) | 5.256.600 | 488,3 MB | 173,4 MB |

Kopyalarda sensör değerleri %1 çarpımsal Gauss gürültüsü alır (seed sabit); errors/maint/failures aynı ofsetle kopyalanır,
böylece etiketler tutarlı kalır (L'de pozitif satır = 6 × 17.184 = 103.104). Küçük boyut **makine ekseninde** kesildi;
zaman ekseni bozulmadığı için zaman bazlı train/test ayrımı her boyutta aynıdır. **Kopyalar yeni arıza örüntüsü üretmez.**

## 3. Mimari

İki mimari tasarlandı (Öğrenci 5; şemalar `reports/mimari/`):

**Batch (medallion):** ham CSV → **bronze** (Parquet, şema açık, ham) → **silver** (kalite pipeline'ı) → **gold** (58 özellik +
etiket) → **skor** (eğitilmiş Random Forest) → **rapor** (son saatteki en riskli 10 makine). Her katman Parquet olarak diske
yazılır; bu, Konu 12'deki lakehouse "bronze-silver-gold" yaklaşımının tek makinelik karşılığıdır.

**Gerçek zamanlı (Spark Structured Streaming):** sensör simülatörü test dönemi telemetrisini saniyede R olay hızında
JSON-lines dosyaları olarak yazar (atomik rename). Aynı akış iki sorguyu besler:
Q1 *alarm* — stateless; batch katmanında hesaplanmış makine normal profiliyle **stream-static join**, |z| > 3 ise alarm;
Q2 *pencere* — stateful; event-time üzerinde 1 dk pencere / 30 sn kayma, **watermark 2 dk**. Her iki sorgu checkpoint tutar.

**Teknoloji:** PySpark 4.3.0 (local[*], driver 12 GB, `shuffle.partitions = 32`), Java 17.0.12, Python 3.12.10,
pandas, scikit-learn (yalnızca PR eğrisi ve bileşen bazlı AP), matplotlib. Donanım: Windows 11, Intel i7-13700H
(14 çekirdek / 20 thread), 32 GB RAM.

## 4. Yöntem

### 4.1 Özellik grupları (Öğrenci 3, `features.py`)

| Grup | Özellikler | Spark tekniği |
|---|---|---|
| G1 Ham (4) | volt, rotate, pressure, vibration | — |
| G2 Pencere (40) | her sensör için son 3 s ve 24 s mean/std/min/max; 24 s ortalamadan sapma; 1 s fark | `Window.partitionBy("machineID").orderBy(ts).rangeBetween(-(W-1)·3600, 0)` |
| G3 Hata logu (5) | son 24 s error1–5 sayısı | pivot → left join → kayan toplam |
| G4 Bakım (4) | comp1–4 son değişimden bu yana saat | full outer join + `last(ignorenulls)` |
| G5 Makine (5) | yaş, model one-hot | **broadcast join** |

**Veri sızıntısı kontrolü:** Özellik pencereleri yalnızca geçmişi kapsar (üst sınır 0); etiket penceresi bilerek geleceğe bakar
`rangeBetween(1, 24·3600)`. Makine 1 için tüm pencere özellikleri, hata sayıları ve etiket pandas ile bağımsız hesaplandı;
fark **0** (kayan nokta düzeyinde 5,7·10⁻¹⁴). M'deki pozitif satır sayısı (17.184) EDA'daki pandas hesabıyla birebir aynıdır.

### 4.2 Model (Öğrenci 4, `train.py`)

- **Zaman bazlı ayrım:** train ≤ 2015-09-30 23:00 (654.600 satır), test ≥ 2015-10-02 00:00 (219.100 satır). Aradaki 24 saatlik
  boşluk, train'in son etiketlerinin test dönemine bakmasını engeller. Rastgele ayırma kullanılmadı.
- **Modeller (Spark MLlib Pipeline):** VectorAssembler → RandomForestClassifier (60 ağaç, derinlik 10) ; baseline:
  StandardScaler → LogisticRegression.
- **Dengesizlik:** `weightCol` ile dengeli sınıf ağırlığı (w = N / (2·N_sınıf)).
- **Eşik seçimi test verisine bakmadan:** Ocak–Temmuz ile eğitilen modelin Ağustos–Eylül (doğrulama) tahminlerinde F1'i en
  yüksek yapan eşik seçildi; sonra model tüm train ile yeniden eğitildi.
- **Metrikler:** PR-AUC (ana), ROC-AUC, seçilen eşikte precision/recall/F1, confusion matrix, **olay bazında recall**
  (her arızadan önceki 24 saatte en az bir alarm), eğitim süresi. Rastgele bir modelin PR-AUC'u pozitif oranına eşittir (0,018).

### 4.3 Ablation (Öğrenci 4, `ablation.py`)

Aynı Random Forest, aynı seed ve aynı zaman ayrımıyla yalnızca **girdi özellikleri** değiştirildi. Ana metrik PR-AUC.
Bileşen bazlı AP: pozitiflerden yalnızca ilgili bileşenin arızasına giden saatler + tüm negatifler.

### 4.4 Veri kalitesi (Öğrenci 2)

Azure verisi temiz olduğundan, pipeline'ı ölçmek için M'nin bir kopyasına **bilinen** hatalar enjekte edildi ve her bozulan
satır etiketlendi (ground truth). Pipeline (tamamı Spark yerleşik fonksiyonları): tekrar silme → fiziksel aralık kontrolü →
makine bazında robust z (medyan/MAD, eşik 6) → donmuş sensör (6 s std = 0) → beklenen saatlik ızgara ile eksik saat ekleme →
makine içinde ileri/geri doldurma ve uzun boşluk işareti → gürültülü makine tespiti (1 s farkın IQR tabanlı std'si) ve
yalnızca geçmişe bakan yumuşatma.

> **Uygulama notu:** İlk enjeksiyonda Spark'ın `rand()` ifadesi planın iki yerinde ayrı hesaplandığı için değeri bozulan satır
> ile etiketlenen satır farklı çıktı ("impossible" etiketli 6.089 satırın yalnızca 76'sında imkânsız değer vardı). Rastgele
> sayılar önce sütun olarak üretilip `localCheckpoint()` ile sabitlenerek düzeltildi; sonrasında etiket–değer uyumu tamdır.
> Bu, lazy evaluation'ın nondeterministik ifadelerle etkileşimine somut bir örnektir.

### 4.5 Benchmark metodolojisi (`timing.py`)

B1–B4: 1 ısınma + 3 ölçüm, **medyan** raporlandı. Spark ölçümleri bir **action** ile biter (`count()`, `collect()` küçük sonuç
veya `write.format("noop")`); ölçümler arası `clearCache()`. Bellek, işlem süresince arka planda 50 ms'de bir örneklenen
süreç RSS'inin tepesidir (Spark'ta driver JVM dahil). Model eğitimi, B7 batch ve B6 streaming tek çalıştırmadır.

## 5. Keşifsel bulgular (Öğrenci 1)

- **Her bileşenin bir "imza" sensörü var** (Grafik 04; `eda_bulgular.json`): arızadan önceki 24 saatte, makinenin kendi
  normaline göre ortalama z-sapma — comp1→volt **+1,29**, comp2→rotate **−1,47**, comp3→pressure **+2,11**,
  comp4→vibration **+1,80**; diğer tüm sensör–bileşen çiftlerinde |z| < 0,11.
- **Hata kodları arızanın habercisi:** makine-saatlerin %1,97'si "arızaya 24 saat kala" dönemindedir; hata kayıtlarında bu
  oran error1 %19,4 (9,9×) … error5 %50,3 (**25,6×**).
- **Simülasyon izi** (`ariza_oncesi_zamanlama.json`): 3.919 hata kaydının **1.002'si arızadan tam 24 saat önce**; 719 arıza
  olayının 705'inde önceki 24 saatte en az bir hata var. Sensör sapması arızadan 48 saat önce de aynı büyüklükte
  (|z| ≈ 1,2–2,3), 72 saat önce ise ≈ 0 — yani sapma 48–72 saat önce başlıyor ve arızaya kadar sabit kalıyor.
- Makine başına arıza: model1 11,8 → model4 5,7; yaş 11–20 grubunda ≈ 9,2–9,5, 0–10 grubunda ≈ 5,4–5,9.
  Arızadan önceki 48 saatte ortalama devir 418,4, normal dönemde 447,7 (`agg_ariza_oncesi_48s.csv`).
- Sensörler arası Pearson korelasyonu ≈ 0 (Grafik 02) — gerçek makinelerde beklenmez, simülasyonun bir başka işaretidir.

## 6. Deneyler ve sonuçlar

### 6.1 Ana model (`model_sonuclari.csv`, Grafik 08)

| Model | PR-AUC | ROC-AUC | Eşik | Precision | Recall | F1 | Olay recall | Eğitim |
|---|---|---|---|---|---|---|---|---|
| Rastgele (referans) | 0,018 | – | – | – | – | – | – | – |
| Logistic Regression | 0,840 | 0,997 | 0,87 | 0,731 | 0,877 | 0,798 | 162/163 | 7,7 sn |
| Random Forest | **0,9985** | 1,000 | 0,56 | 0,992 | 0,995 | 0,993 | **163/163** | 15,7 sn |

RF'nin confusion matrix'i (test): TP 3.921 · FP 31 · FN 21 · TN 215.127. Accuracy 0,9998'dir ama **bilgi vermez**: her saate
"arıza yok" diyen model de ≈ 0,982 accuracy alırdı. Medyan erken uyarı süresi 24 saattir (alarm, etiket penceresinin ilk saatinde başlar).

**Neden bu kadar yüksek?** Bölüm 5'teki simülasyon izi: hata kayıtları arızadan tam 24 saat önce üretildiği ve etiket penceresi
de 24 saat olduğu için "son 24 saatteki hata sayısı" etiketin sınırını neredeyse birebir verir. Özellik önemi bunu doğrular:
ilk dört özellik error5/1/2/3 sayılarıdır (`ozellik_onemi.csv`). Bu sonuç **kodda sızıntı değil** (Bölüm 4.1), veri setinin
üretim biçiminin bir sonucudur.

### 6.2 Araştırma sorusunun cevabı — ablation (`ablation.csv`, Grafik 07)

**A) Veri kaynağı (M, PR-AUC):**

| Özellik seti | PR-AUC | | Özellik seti | PR-AUC |
|---|---|---|---|---|
| G1 ham sensör | 0,062 | | G1–G4 + bakım | 0,997 |
| G1+G2 + pencere | 0,227 | | G1–G5 hepsi | 0,9985 |
| G1+G2+G3 + hata logu | **0,990** | | G3+G4+G5 sensörsüz | 0,958 |
| | | | G3 sadece hata logu | 0,753 |

*Yorum:* En büyük sıçrama hata loglarıyla gelir (0,227 → 0,990). Sensörsüz model bile 0,958'e ulaşır; bu veri setinde
**olay logları sensörlerden daha değerlidir**. Ama tek başına hata logu (0,753) yetmez: bakım geçmişi ve makine bilgisi eklenince
0,958'e çıkar; sensörler eklenince 0,9985 olur → kaynaklar birbirini tamamlar. Bileşen bazında sensörsüz modelin en zayıf olduğu
yerler comp1 (AP 0,66) ve comp3 (0,55); bu boşluğu sensörler kapatır.

**B) Hangi sensör? (bileşen bazlı AP, Grafik 07-B):** Yalnızca sensör modelinde (G1+G2) bir sensörü çıkarınca **sadece kendi
bileşeninin** AP'si çöker: volt → comp1 **−%83**, rotate → comp2 **−%94**, pressure → comp3 **−%87**, vibration → comp4 **−%70**;
diğer bileşenlerde değişim küçüktür ya da pozitiftir. Tam modelde de aynı köşegen görülür (volt çıkarılınca comp1 AP 0,990 → 0,735;
pressure çıkarılınca comp3 0,985 → 0,828). *Yorum:* "En değerli sensör" yoktur; **her sensör belirli bir arıza tipinin habercisidir**.
Bu, EDA'daki z-sapma tablosuyla (Bölüm 5) birebir tutarlıdır.

**C) Ham mı, zaman bağlamı mı? (yalnızca sensör):** ham 0,062 · ham+3 s 0,116 · ham+24 s **0,219** · ham+3 s+24 s 0,227.
*Yorum:* Tek saatlik okuma gürültülüdür; 24 saatlik ortalama gürültüyü bastırıp kalıcı sapmayı ortaya çıkarır. 3 saatlik pencere
24 saatliğe çok az şey ekler.

**Neden sensörler tek başına zayıf (0,227)?** Sensör sapması arızadan 48–72 saat önce başlayıp sabit kaldığı için sensörler
"arızaya 24 saat var" ile "arızaya 30 saat var" durumlarını ayırt edemez; ikincisi etikette 0'dır → yanlış alarm. Yani sensörlerin
değeri, **etiket ufku** (24 saat) ile **sinyalin başladığı an** uyuştuğu ölçüde ortaya çıkar. (Bu çıkarım `ariza_oncesi_zamanlama.json`
verisine dayanır; daha uzun ufuklu etiketle ayrıca test edilmedi.)

**D) Veri boyutu (`ablation.csv`, D):**

| Boyut | Eğitim satırı | Tam model PR-AUC | Sadece sensör PR-AUC | Eğitim süresi (tam / sensör) |
|---|---|---|---|---|
| S | 78.552 | 0,988 | 0,343 | 5,2 / 6,1 sn |
| M | 654.600 | 0,9985 | 0,227 | 18,0 / 20,6 sn |
| L | 3.927.600 | 0,998 | 0,241 | 87,3 / 91,3 sn |

*Yorum:* L'deki veri M'nin gürültülü kopyalarıdır; **daha çok satır daha çok bilgi değildir**, PR-AUC değişmedi. Eğitim süresi ise
satır sayısıyla yaklaşık doğrusal arttı (5 kat satır → ~5 kat süre). S'nin farklı sonucu (sensör 0,343) yalnızca 12 makinelik küçük
test setinin varyansındandır. Bu deney model kalitesi için değil, **ölçeklenebilirlik maliyeti** için anlamlıdır.

**E) Veri kalitesi (`ablation.csv`, E; Grafik 07e):** Tam model: orijinal 0,9985 · kirli 0,990 · kirli→temiz **0,998**.
Kirli veride comp3 AP 0,87 ve comp1 AP 0,94'e düşer; temizlenince 0,98 ve 0,99'a döner. Yalnızca sensör modelinde fark yoktur
(0,227 / 0,230 / 0,224 — gürültü seviyesinde). *Yorum:* Temizlik en çok, tek bir sensöre bağımlı bileşenlerde (pressure→comp3,
volt→comp1) işe yarar; enjekte edilen spike ve imkânsız değerler o sensörün 24 saatlik istatistiklerini bozar.

### 6.3 Veri kalitesi pipeline'ı (`enjeksiyon_ozeti.json`, `kalite_raporu.json`, Grafik 09)

| Hata tipi | Enjekte | Yakalanan | Recall | Precision |
|---|---|---|---|---|
| Uç değer (spike + imkânsız) | 6.173 | 6.173 | 1,00 | 0,992 (50 yanlış alarm) |
| Donmuş sensör | 72 satır | 72 | 1,00 | 1,00 |
| Eksik hücre (satır) | 68.396 | 68.396 | 1,00 | 1,00 |
| Tekrar eden satır | 4.473 | 4.473 silindi | – | – |
| Eksik saat | 41 | 41 eklendi | – | – |
| Gürültülü makine | 10 | 10 | 1,00 | 1,00 |

Orijinal (temiz) veriye uygulandığında 51 satır uç değer olarak işaretlendi (dağılımın doğal kuyrukları); başka işaret yok.
*Yorum ve sınırlılık:* Enjekte edilen hatalar belirgin olduğu için (5–10 kat, negatif değer) tespit kolaydır; gerçek arızalı
sensörler daha ince bozulur. Temizlenmiş veride 116 satır yeniden "donmuş" görünür: 24 saatlik boşluk ileri doldurmayla aynı
değere doldurulunca düz çizgi oluşur (Grafik 09 sağ). Bu yüzden pipeline uzun boşlukları `flag_long_gap` ile ayrıca işaretler.

### 6.4 Prescriptive çıktılar (`esik_takasi.csv`, `riskli_makineler_2015-10-15.csv`, `batch_rapor_*.csv`)

| Eşik | Precision | Recall | F1 | Günlük alarm-saati | Yakalanan arıza olayı |
|---|---|---|---|---|---|
| 0,1 | 0,284 | 1,000 | 0,442 | 150,9 | 163/163 |
| 0,3 | 0,800 | 1,000 | 0,889 | 53,5 | 163/163 |
| 0,5 | 0,990 | 0,996 | 0,993 | 43,1 | 163/163 |
| 0,7 | 0,995 | 0,983 | 0,989 | 42,3 | 163/163 |
| 0,9 | 0,997 | 0,848 | 0,916 | 36,4 | 161/163 |

*Yorum:* Eşik düştükçe yanlış alarm (bakım ekibinin boşa gitmesi) artar; yükseldikçe arıza kaçırılır. Kaçırılan bir arızanın
maliyeti yanlış alarmdan çok daha yüksekse eşik düşük seçilmelidir. Bu veride 0,3–0,7 aralığı tüm olayları yakalar.
15 Ekim 2015 06:00 anında en riskli makinenin skoru 0,108'dir — hiçbiri eşiği (0,56) geçmez ve gerçekten hiçbirinde 24 saat içinde arıza olmamıştır.

### 6.5 Performans: format, motor ve ölçeklenebilirlik (Öğrenci 3; `benchmarks.csv`, Grafik 05–06)

**CSV vs Parquet (Spark, medyan sn):**

| Boyut | Disk CSV / Parquet | B1 okuma + makine×gün agg | B2a tek sütun | B2b `machineID=7` filtresi |
|---|---|---|---|---|
| S | 9,1 / 3,5 MB | 0,34 / 0,24 | 0,12 / 0,11 | 0,11 / 0,10 |
| M | 76,4 / 28,9 MB | 0,51 / 0,39 | 0,18 / 0,14 | 0,15 / 0,13 |
| L | 488,3 / 173,4 MB | 1,64 / **0,55** | 0,64 / **0,19** | 0,50 / **0,18** |

*Neden?* Parquet sütunlu ve sıkıştırılmıştır (snappy): disk 2,6–2,8 kat küçük; okurken metin→sayı dönüşümü yok; yalnızca istenen
sütun okunur (**column pruning**, `ReadSchema`); blok başına min/max istatistikleriyle filtreye uymayan bloklar atlanır
(**predicate pushdown**). `explain()` çıktısında CSV için de `PushedFilters` görünür (`explain_ornekleri.txt`), ancak CSV'de filtre
satır satır ayrıştırma sırasında uygulanır, dosyanın tamamı yine okunur. Küçük veride fark azdır çünkü süreyi Spark'ın sabit
iş başlatma maliyeti belirler.

**Pandas vs Spark (Parquet oku + makine×gün agg, medyan):** S 0,03 / 0,31 sn · M 0,20 / 0,40 sn · L 1,19 / **0,53** sn
(pandas / Spark). Tepe bellek: pandas 141 → 1.029 MB; Spark 1.432 → 2.715 MB (JVM dahil).
*Neden?* Spark her iş için plan kurar, görevlere böler ve JVM ile Python arasında koordinasyon yapar; küçük veride bu sabit maliyet
işin kendisinden büyüktür. Pandas tek çekirdekte çalışır; L'de Spark'ın 20 thread'le paralel çalışması sabit maliyeti aşar.
Kesişim M ile L arasındadır. Pandas'ın belleği veriyle doğrusal büyür ve tek makinenin RAM'iyle sınırlıdır; Spark ise veriyi
diske taşırabilir ve küme genelinde dağıtabilir.

**Özellik üretimi (B4, window + join + etiket, noop):** S 2,4 sn · M 5,2 sn · L 23,9 sn — 6 kat veri için ~4,6 kat süre.

### 6.6 Batch ve gerçek zamanlı mimari (Öğrenci 5; `benchmarks.csv` B7, `streaming.csv`, Grafik 10–11)

**Batch uçtan uca (tek çalıştırma):**

| Boyut | bronze | silver | gold | skor | rapor | Toplam | Satır/sn | Tepe bellek |
|---|---|---|---|---|---|---|---|---|
| S | 2,3 | 52,5 | 9,4 | 3,0 | 0,9 | 68,1 sn | 1.543 | 2.861 MB |
| M | 1,7 | 64,5 | 16,6 | 6,3 | 0,9 | 90,0 sn | 9.735 | 6.481 MB |
| L | 4,3 | 280,5 | 47,2 | 15,0 | 0,9 | 347,8 sn | 15.116 | 13.019 MB |

*Yorum:* Throughput boyutla artıyor (sabit maliyetler büyük veriye yayılıyor). En pahalı aşama **silver**: içinde ~10 ayrı Spark işi
(sayımlar, medyan/MAD için `percentile_approx`, gürültülü makine tespiti) vardır ve ara sonuçlar cache'lenmediği için her iş bronze'u
yeniden okur. S'de bile 52 sn sürmesi bu sabit maliyetin göstergesidir; `cache()`/`checkpoint` ile kısaltılabilir (yapılmadı).

**Streaming (her hız 60 sn, 1 sn tetik):**

| Hedef olay/sn | İşlenen / gönderilen | Throughput | Gecikme p50 / p95 | Mikro-batch süresi | Alarm | Pencere state |
|---|---|---|---|---|---|---|
| 100 | 6.000 / 6.000 | 100 | 3,40 / 3,40 sn | 0,76 sn | 146 | 400 satır |
| 1.000 | 60.000 / 60.000 | 1.008 | 3,26 / 3,26 sn | 0,72 sn | 1.192 | 400 satır |
| 10.000 | 600.000 / 600.000 | 10.073 | 2,25 / 3,24 sn | 0,82 sn | 12.992 | 400 satır |

*Yorum:* Sistem üç hızda da doymadı (her olay işlendi, throughput = gönderim hızı). Gecikme olay hızıyla artmıyor; ~3 saniyelik
gecikmeyi veri miktarı değil, mikro-batch döngüsünün sabit maliyeti (dosya listeleme, sorgu planlama, iki sorgunun aynı çekirdekleri
paylaşması) belirliyor. Watermark sayesinde stateful pencere sorgusunun state'i her hızda 400 satırda sabit kaldı; watermark olmasaydı
state sınırsız büyürdü. Doyma noktasını bulmak için 10.000 olay/sn'nin üstü denenmedi.

**Batch vs streaming:**

| | Batch | Streaming |
|---|---|---|
| Gecikme | dakikalar (M: 90 sn, L: 348 sn uçtan uca) | saniyeler (p50 2,3–3,4 sn) |
| Ne için uygun | model eğitimi, özellik üretimi, raporlama, geçmiş analiz | anlık alarm, eşik aşımı, canlı izleme |
| Karmaşıklık | düşük (tek iş, yeniden çalıştırılabilir) | yüksek (watermark, state, checkpoint, geç gelen veri) |
| Hata toleransı | iş baştan çalıştırılır | checkpoint'ten devam |
| Bu projede | gold + model + risk raporu | z-skoru alarmı + pencere özetleri |

**Edge vs merkez:** Basit eşik/z-skoru kontrolü (Q1) makinenin yanında, edge cihazda çalışabilir; model eğitimi, 24 saatlik özellikler
ve filo genelinde risk sıralaması merkezde (batch) yapılmalıdır.

## 7. Sınırlılıklar

1. **Simüle veri:** Hata kayıtları arızadan tam 24 saat önce üretilmiş; sensörler arası korelasyon ≈ 0. Hata loglarının katkısı ve
   0,9985 PR-AUC muhtemelen gerçek fabrikada elde edilemez.
2. **Sentetik ölçekleme yeni bilgi üretmez** — D deneyi ölçeklenebilirlik içindir.
3. **Tek makine, local mode:** Çok düğümlü kümede ağ ve shuffle maliyetleri sonuçları değiştirir.
4. **Tek ölçümler:** Model eğitimi, batch (B7) ve streaming (B6) birer kez ölçüldü; B1–B4 medyan-of-3'tür.
5. **Streaming:** Kafka yerine dosya kaynağı; olay zamanı simülatörün gönderim anı; doyma noktası ölçülmedi.
6. **Kalite deneyi:** Enjekte edilen hatalar belirgindir; ileri doldurma uzun boşlukta düz çizgi üretir.
7. **Model:** Hiperparametre araması yapılmadı; olay bazında recall için test döneminde 163 arıza olayı vardır (küçük örnek).

## 8. Sonuç

"Arıza tahmini için hangi veriler gerçekten değerlidir?" sorusuna bu veri seti için verdiğimiz cevap:

1. **Olay logları (hata kodları) en değerli kaynaktır** — tek başına sensörlerden çok daha güçlü (0,753 vs 0,227); ancak bu, simülasyonun
   hataları arızadan tam 24 saat önce üretmesinden kaynaklanır ve gerçek sistemde doğrulanmalıdır.
2. **Sensörler bileşene özgüdür:** her sensör kendi bileşeninin arızasını haber verir (çıkarınca o bileşenin AP'si %70–94 düşer).
   Bu yüzden "tek en iyi sensör" seçmek yanlıştır; hepsi gereklidir.
3. **Zaman bağlamı ham değerden değerlidir:** 24 saatlik pencere PR-AUC'u 0,062'den 0,219'a çıkarır.
4. **Daha çok kopya veri modeli iyileştirmez**, yalnızca maliyeti artırır (eğitim 5 → 87 sn); **daha temiz veri** ise tek sensöre
   bağımlı arıza tiplerinde fark yaratır (comp3 AP 0,87 → 0,98).
5. Teknik olarak: Parquet, büyük veride CSV'den ~3 kat hızlı ve ~2,8 kat küçük; Spark 1 milyon satırın altında pandas'tan yavaş,
   5 milyonda 2,2 kat hızlı; streaming mimarisi 10.000 olay/sn'de saniyeler mertebesinde alarm üretebiliyor.

## Kaynakça (APA 7)

Apache Software Foundation. (2026). *Apache Spark documentation* (Version 4.x). https://spark.apache.org/docs/latest/

Apache Software Foundation. (2026). *Structured Streaming programming guide*. Apache Spark documentation içinde. https://spark.apache.org/docs/latest/

Apache Software Foundation. (2026). *Apache Parquet documentation*. https://parquet.apache.org/docs/

Biswas, A. (t.y.). *Microsoft Azure predictive maintenance* [Veri seti]. Kaggle. https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance

Fourny, G. (2026). *The big data textbook: From clay tablets to lakehouses* (3rd ed.).

Kleppmann, M. (2017). *Designing data-intensive applications*. O'Reilly Media.

Leskovec, J., Rajaraman, A., & Ullman, J. D. (2020). *Mining of massive datasets* (3rd ed.). Cambridge University Press.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

Shahnawaz, M., & Kumar, M. (2025). A comprehensive survey on big data analytics: Characteristics, tools and techniques. *ACM Computing Surveys, 57*(8), Article 196.
