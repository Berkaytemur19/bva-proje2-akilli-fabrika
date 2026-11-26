# Proje 2 — Akıllı Fabrika Sensör Verilerinde Arıza Analizi: Sınav Soruları

> 10 soru · 5 seçenek · her öğrenci rolünden 2 soru · hocanın şablonu (slayt 48).
> Cevap harfi dağılımı: A 2 · B 2 · C 2 · D 2 · E 2. Açıklamalar en altta (çalışma notu).

---

**Öğrenci 1 — Veri hazırlama ve EDA**

SORU: Projede "sonraki 24 saat içinde arıza" etiketinin pozitif oranı yaklaşık %2'dir. Bu durumda modeli değerlendirmek için accuracy (doğruluk) yerine PR-AUC, precision ve recall kullanılmasının temel nedeni aşağıdakilerden hangisidir?
A) Accuracy yalnızca regresyon problemlerinde hesaplanabilir.
B) Her saate "arıza yok" diyen bir model bile yaklaşık %98 accuracy alır ama hiçbir arızayı yakalamaz.
C) PR-AUC, Spark'ta accuracy'den daha hızlı hesaplanır.
D) Accuracy, zaman serisi verisinde tanımsızdır.
E) Pozitif oranı düşük olduğunda precision ve recall her zaman 1'e eşittir.
CEVAP: B

SORU: Keşifsel analizde her arıza türünden önceki 24 saatte sensörlerin, makinenin kendi normaline göre sapması (z-skoru) incelenmiştir. comp3 bileşeninin arızasından önce en belirgin sapmayı gösteren sensör hangisidir?
A) volt (gerilim)
B) rotate (devir)
C) Dört sensör de eşit sapar.
D) pressure (basınç)
E) vibration (titreşim)
CEVAP: D

**Öğrenci 2 — Veri kalitesi pipeline'ı**

SORU: Kalite pipeline'ında ani sıçramaları (spike) tespit etmek için ortalama/standart sapma yerine makine bazında medyan ve MAD (median absolute deviation) kullanılmasının nedeni nedir?
A) Medyan ve MAD uç değerlerden etkilenmez; uç değerler, onları bulmaya çalışan ölçütü bozmaz.
B) Medyan, ortalamadan her zaman daha büyük değer verir.
C) Spark'ta ortalama fonksiyonu bulunmadığı için.
D) MAD, eksik değerleri otomatik olarak doldurur.
E) Medyan yalnızca kategorik verilerde tanımlıdır.
CEVAP: A

SORU: Temizleme sırasında 24 saatlik donmuş sensör bölümü silinip boşluk "ileri doldurma" (son geçerli değeri tekrarlama) ile doldurulduğunda kalite raporunda ne gözlenmiştir ve doğru yorum hangisidir?
A) Boşluklar tamamen kaybolmuş, hiçbir yan etki oluşmamıştır.
B) Tüm satırlar silinmiş, veri seti küçülmüştür.
C) Doldurulan değerler rastgele gürültü içermiştir.
D) Model PR-AUC'u sıfıra düşmüştür.
E) Uzun boşluk aynı değerle dolduğu için yeniden "donmuş sensör" gibi düz bir çizgi oluşmuştur; bu yüzden uzun boşluklar ayrıca işaretlenmelidir.
CEVAP: E

**Öğrenci 3 — Spark ile büyük ölçekli aggregation**

SORU: Özellik üretiminde `Window.partitionBy("machineID").orderBy("ts").rangeBetween(-(W-1)*3600, 0)` kullanılmıştır. Pencerenin üst sınırının 0 olmasının amacı nedir?
A) Shuffle işlemini tamamen ortadan kaldırmak.
B) Pencerenin tüm veri setini kapsamasını sağlamak.
C) Özelliklerin yalnızca şimdiki ve geçmiş saatleri kullanmasını sağlayarak gelecekteki bilgiyle veri sızıntısını önlemek.
D) Parquet dosyalarının sıkıştırılmasını sağlamak.
E) Makineler arasında ortalama almak.
CEVAP: C

SORU: 5,26 milyon satırlık veride `machineID = 7` filtreli okuma Parquet'te CSV'den belirgin şekilde hızlı ölçülmüştür. Bunun en doğru teknik açıklaması hangisidir?
A) Parquet sütunlu ve sıkıştırılmıştır; blok (row group) bazında tuttuğu min/max istatistikleri sayesinde filtreye uymayan bloklar okunmadan atlanabilir (predicate pushdown).
B) CSV dosyaları Spark tarafından hiç okunamaz.
C) Parquet verileri her zaman RAM'de tutar.
D) CSV dosyaları otomatik olarak makine numarasına göre bölümlenmiştir.
E) Parquet, sorguyu GPU üzerinde çalıştırır.
CEVAP: A

**Öğrenci 4 — Arıza tahmin modeli ve ablation**

SORU: Ablation deneyinde yalnızca sensör özellikleriyle (ham + pencere) PR-AUC ≈ 0,23 iken hata logu sayıları eklenince ≈ 0,99'a çıkmıştır. Veri incelendiğinde hata kayıtlarının büyük kısmının arızadan tam 24 saat önce üretildiği görülmüştür. En doğru yorum hangisidir?
A) Sensör verisi arıza tahmininde tamamen değersizdir.
B) Model veri sızıntısı nedeniyle test verisini ezberlemiştir.
C) Random Forest yerine Logistic Regression kullanılsaydı fark oluşmazdı.
D) Veri boyutu arttıkça hata loglarının etkisi kaybolur.
E) Hata logları bu veri setinde arızanın en güçlü habercisidir; ancak simülasyonun hataları etiket penceresiyle aynı 24 saatte üretmesi bu katkıyı abartabilir, gerçek fabrikada doğrulanmalıdır.
CEVAP: E

SORU: Modelin eğitim ve test verisinin rastgele değil, zamana göre (Ocak–Eylül eğitim, Ekim–Aralık test, arada 24 saat boşluk) ayrılmasının nedeni nedir?
A) Rastgele ayırma Spark'ta desteklenmez.
B) Rastgele ayırmada aynı arızanın komşu saatleri hem eğitimde hem testte bulunur; model geleceği "görmüş" olur ve başarı olduğundan yüksek ölçülür.
C) Zamana göre ayırma eğitim süresini yarıya indirir.
D) Test setinin pozitif oranını %50'ye çıkarmak için.
E) Zamana göre ayırma sınıf dengesizliğini ortadan kaldırır.
CEVAP: B

**Öğrenci 5 — Batch ve gerçek zamanlı mimari**

SORU: Structured Streaming işinde `withWatermark("event_time", "2 minutes")` kullanılmıştır. Watermark'ın temel işlevi nedir?
A) Olayları şifreleyerek güvenli iletim sağlamak.
B) Her mikro-batch'i tam 2 dakikada bir tetiklemek.
C) 2 dakikadan daha geç gelen olayların artık beklenmeyeceğini belirterek eski pencerelerin kapatılmasını ve state'in sınırsız büyümemesini sağlamak.
D) Checkpoint dosyalarını 2 dakikada bir silmek.
E) Olayların gönderim hızını 2 dakikalık ortalamaya sabitlemek.
CEVAP: C

SORU: Spark ile performans ölçümü yaparken ölçülen işlemin `count()` veya `write.format("noop")` gibi bir action ile bitirilmesi neden zorunludur?
A) Action olmadan Spark hata verir ve program durur.
B) Action'lar veriyi otomatik olarak Parquet'e dönüştürür.
C) Action kullanmak bellek kullanımını sıfırlar.
D) Spark lazy evaluation kullanır; dönüşümler (filter, groupBy, window) yalnızca bir action istendiğinde çalışır, aksi halde ölçülen süre gerçek işi içermez.
E) Action'lar yalnızca streaming sorgularında gereklidir.
CEVAP: D

---

## Açıklamalar (çalışma notu — sınava girmez)

1. Test dönemi pozitif oranı %1,80, tüm veride %1,96 (`eda_bulgular.json`, `model_sonuclari.csv`). "Hep 0" modeli ≈ %98 accuracy.
2. comp3 → pressure ortalama z = +2,11; diğer sensörler |z| < 0,11 (`eda_bulgular.json`, Grafik 04).
3. Spike'lar ortalama ve std'yi büyütür → z-skoru küçülür, spike gizlenir. Medyan/MAD bundan etkilenmez.
4. Kirli→temiz veride 116 "donmuş" satır kaldı (`kalite_raporu.json`); `flag_long_gap` bunun için var.
5. Etiket bilerek geleceğe bakar `(t, t+24s]`; özellikler bakmaz. Makine 1'de pandas ile karşılaştırıldı, fark 0.
6. L boyutunda filtreli okuma: CSV 0,50 sn, Parquet 0,18 sn (`benchmarks.csv`). Explain çıktısında ikisinde de PushedFilters var ama CSV'de dosyanın tamamı yine okunur.
7. 1.002 hata kaydı arızadan tam 24 saat önce (`ariza_oncesi_zamanlama.json`). Sensör sapması 48–72 saat önce başlıyor ve sabit kalıyor → sensörler 24. saati 48. saatten ayıramıyor.
8. Veri sızıntısı (data leakage) kavramı.
9. Watermark olmadan pencere state'i sonsuza dek bellekte tutulurdu.
10. Lazy evaluation; ölçüm disiplini: 1 ısınma + 3 tekrar + medyan.
