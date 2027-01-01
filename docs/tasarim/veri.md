# Veri Setleri

Mozaik-150M **iki dilli** bir modeldir: eğitimde görülen baytların **%50'si Türkçe, %50'si
İngilizce**. Toplam bütçe **parametre başına ~90 bayt**, yani 150M × 90 ≈ **~13,5 milyar bayt**
(gerçek 153,65M parametreyle parametre başına ~88). Her dilde tek bir dev web derlemi yerine farklı
alanlardan seçilmiş, **en kaliteli** parçalar kullanılır.

> Bağlantılar, lisanslar ve boyutlar 27 Aralık 2026'da veri seti sayfalarından kontrol edildi.
> Kullanmadan önce lisansı tekrar kontrol edin. Kullanılan her set `ATTRIBUTION.md`'ye
> lisansıyla birlikte yazılmalıdır.

## Özet

| | Türkçe | İngilizce | Toplam |
|---|---:|---:|---:|
| Pay (görülen bayt) | %50 | %50 | %100 |
| Eğitimde görülen | ~6,76 milyar bayt | ~6,75 milyar bayt | **~13,5 milyar bayt** |
| Benzersiz metin | ~4,9 GB | ~6,75 GB | **~11,65 GB** |
| Sıkıştırılmış indirme | ~2,2 GB | ~3,0 GB | ~5,2 GB |
| Diskte (`uint8` + dizin) | ~4,9 GB | ~6,75 GB | **~11,65 GB** |
| Kaynak sayısı | 9 | 5 | 14 |

- Token = bayt; metnin boyutu doğrudan token sayısıdır (1 GB ≈ 1 milyar bayt).
- **Bütçe:** Parametre başına ~90 bayt. Bilgi miktarı olarak parametre başına ~40 heceye ya da
  ~20 BPE tokenine (Chinchilla oranı) denk gelir.
- **Neden küçüldü (v0.8.42):** Model 300M'den 150M'ye indi, bütçe de yarıya indi (~26,7 → ~13,5
  milyar bayt). Kaynaklar orantılı küçültülmedi; daha zayıf 6 Türkçe kaynak (haber, forum,
  teknoloji ve gezi blogları, sentetik hikâye, yemek tarifi) çıkarıldı, kalanlar korundu. Ayrıntılar
  aşağıda, [1. bölümün](#1-ön-eğitim-türkçe-50) sonunda.
- Pilot: kendi dondurulmuş karışımından ~2 GB (ilk plandaki 20 kaynak ve oranlar); kaynak kaynak
  miktarlar aşağıda [Pilot verisi](#pilot-verisi-mozaik-20m) bölümünde, eğitim ayarları
  [pilot.md](../egitim/pilot.md)'de.

## Pilot verisi (Mozaik-20M)

Pilot, ilk plandaki (~26,7 milyar baytlık, 300M) karışımın **20 kaynağını aynı oranlarda** kullanır
ve bu karışım dondurulmuştur (`pilot_weight`); ana karışımın küçülmesi pilot verisini değiştirmez,
böylece pilot v2 ile sabit bloklu karşılaştırma pilotu aynı veriyi görür. Toplam ~2 GB'a küçültülür
ve hiçbir kaynak tekrar edilmez (her kaynak bir tur). Kaynak payı, ilk plandaki görülen
bayt payıyla aynıdır: `pay = pilot_weight ÷ toplam`. Sonuç **%50,3 Türkçe,
%49,7 İngilizce**.

- **Eğitim verisi:** temizlik ve tekrar ayıklamadan sonra kaynaktan alınan metin (`data/pilot`).
  Ayrıca her kaynaktan ~1 MB doğrulamaya ayrılır.
- **İndirilen (ham):** temizlik ve ayıklama metnin bir kısmını eleyeceği için indirme hedefin
  1,4 katını alır (`data/raw/pilot`).
- Wikisource'un Türkçe bölümü küçüktür (7,2 bin metin); hedefe ulaşmazsa tamamı kullanılır.

**Türkçe**

| Kaynak | Veri seti | Alt küme | Eğitim verisi | İndirilen (ham) | Pay |
|---|---|---|---:|---:|---:|
| `fineweb2_hq_tr` | [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | `tur_Latn` | 351,2 MB | 493,1 MB | %17,6 |
| `wiki_tr` | [BILGEM-AI/BILGE-Wiki-Tr-Plus](https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus) | — | 119,6 MB | 168,8 MB | %6,0 |
| `finepdfs_edu_tr` | [HuggingFaceFW/finepdfs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | `tur_Latn` | 134,5 MB | 189,7 MB | %6,7 |
| `havadis` | [turkish-nlp-suite/Havadis](https://huggingface.co/datasets/turkish-nlp-suite/Havadis) | — | 74,7 MB | 106,0 MB | %3,7 |
| `forum_tr` | [turkish-nlp-suite/ForumSohbetleri](https://huggingface.co/datasets/turkish-nlp-suite/ForumSohbetleri) | 11 alt küme | 74,7 MB | 106,0 MB | %3,7 |
| `ozenli_kultur` | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `KulturHaritasi` | 36,2 MB | 52,1 MB | %1,8 |
| `ozenli_tekno` | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `TeknoYazilar` | 27,9 MB | 40,4 MB | %1,4 |
| `ozenli_gezi` | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `GeziNotlari` | 12,9 MB | 19,5 MB | %0,6 |
| `ozenli_bilim` | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `PopulerBilim` | 14,5 MB | 21,7 MB | %0,7 |
| `ozenli_kose` | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `YazarinKaleminden` | 4,5 MB | 7,7 MB | %0,2 |
| `ozenli_masal` | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `MasalMasal` | 1,3 MB | 3,3 MB | %0,1 |
| `wikisource_tr` | [wikimedia/wikisource](https://huggingface.co/datasets/wikimedia/wikisource) | `20231201.tr` | 7,5 MB | 11,9 MB | %0,4 |
| `bilge_stories` | [BILGEM-AI/BILGE-Synthetic-Stories](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Stories) | — | 67,3 MB | 95,6 MB | %3,4 |
| `bilge_math` | [BILGEM-AI/BILGE-Synthetic-Math](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Math) | — | 74,7 MB | 106,0 MB | %3,7 |
| `recipes_tr` | [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | `structured` | 4,5 MB | 7,7 MB | %0,2 |
| **Toplam** | | | **1.006,1 MB** | **1.429,5 MB** | **%50,3** |

**İngilizce**

| Kaynak | Veri seti | Alt küme | Eğitim verisi | İndirilen (ham) | Pay |
|---|---|---|---:|---:|---:|
| `fineweb_edu_en` | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT` | 485,7 MB | 681,4 MB | %24,3 |
| `cosmopedia_en` | [HuggingFaceTB/cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) | 6 alt küme | 186,8 MB | 263,0 MB | %9,3 |
| `wiki_en` | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | `20231101.en` | 149,5 MB | 210,6 MB | %7,5 |
| `gutenberg_en` | [manu/project_gutenberg](https://huggingface.co/datasets/manu/project_gutenberg) | — | 97,1 MB | 137,4 MB | %4,9 |
| `finemath_en` | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `finemath-4plus` | 74,7 MB | 106,0 MB | %3,7 |
| **Toplam** | | | **993,9 MB** | **1.398,5 MB** | **%49,7** |

Kontrol: `scripts/data/process.py` sonunda `TR … GB · EN … GB` satırında iki dil de görünmelidir.
İlk Colab denemesinde indirme 5. kaynakta (ForumSohbetleri, alt küme adı eksikti) durduğu için
yalnızca ilk 4 Türkçe kaynakla (~0,68 GB, %100 TR) eğitim yapıldı; bu yüzden işleme artık eksik
kaynak varsa çalışmaz ([DEVLOG.md](../../DEVLOG.md)).

## 1. Ön eğitim: Türkçe (%50)

| Alan | Veri seti | Alt küme | Alınacak | ~Boyut | Tur | Lisans |
|---|---|---|---|---:|---:|---|
| Genel web (kaliteli) | [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | `tur_Latn` | Rastgele ~640 bin belge | 2 GB | 1 | ODC-By 1.0 |
| Ansiklopedi | [BILGEM-AI/BILGE-Wiki-Tr-Plus](https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus) | — | `quality_score`'a göre en iyiler | 800 MB³ | 2 | CC BY 4.0¹ |
| Eğitici belgeler | [HuggingFaceFW/finepdfs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | `tur_Latn` | ~900 MB | 900 MB³ | 2 | ODC-By 1.0 |
| Kültür ve sanat | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `KulturHaritasi` | Tamamı (133 bin) | 485 MB | 1 | CC BY-SA 4.0 |
| Popüler bilim | OzenliDerlem | `PopulerBilim` | Tamamı (23 bin) | 97 MB | 2 | CC BY-SA 4.0 |
| Köşe yazıları | OzenliDerlem | `YazarinKaleminden` | Tamamı (75 bin) | ~60 MB | 1 | CC BY-SA 4.0 |
| Masallar | OzenliDerlem | `MasalMasal` | Tamamı (2,6 bin) | 9 MB | 2 | CC BY-SA 4.0 |
| Klasik metinler | [wikimedia/wikisource](https://huggingface.co/datasets/wikimedia/wikisource) | `20231201.tr` | Tamamı (7,2 bin metin) | ölçülecek | 2 | CC BY-SA 3.0 / GFDL |
| Sentetik matematik | [BILGEM-AI/BILGE-Synthetic-Math](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Math) | — | ~135 bin anlatım | 500 MB | 1 | Apache 2.0 |
| **Toplam** | | | | **~4,9 GB** | | |

Tekrarlarla görülen: 4,9 GB + 1,86 GB (2 turlu kaynaklar) ≈ **6,76 milyar bayt**.

³ Sayfada Türkçe alt kümenin boyutu verilmiyor; kaynak daha küçük çıkarsa fark FineWeb2-HQ'dan tamamlanır.

¹ Kartta CC BY 4.0 yazıyor, ama metin Vikipedi'den geldiği için asıl lisans CC BY-SA.

**Seçim (150M, v0.8.42).** Bütçe yarıya inince kalite sırasına göre seçildi:

- **Kalanlar:** ansiklopedi, eğitici PDF'ler, OzenliDerlem'in özenle yazılmış alt kümeleri (kültür,
  popüler bilim, köşe yazısı, masal), klasik metinler ve matematik. Küçük ve değerli kaynaklar
  eskisi gibi 2 tur görülür. FineWeb2-HQ (FineWeb-2'nin en iyi %10'u) 4,7 GB'tan 2 GB'a indi; dile
  genel çeşitlilik ve güncel kullanım buradan gelir. Sentetik matematik tek tura indi (sentetik
  metnin tekrarı daha az öğretir).
- **Çıkarılanlar** (yalnızca pilot karışımında kalır): Havadis (haber; FineWeb2-HQ'da bol),
  ForumSohbetleri (gündelik, gürültülü dil; sohbet yeteneği SFT'den gelir), TeknoYazilar ve
  GeziNotlari (blog; FineWeb2-HQ'yla örtüşür), BILGE-Synthetic-Stories (basit sentetik hikâyeler),
  Turkish-Recipe-Corpus (dar ve kalıp metin).

OzenliDerlem'in diğer alt kümeleri (`ViralMedya`, `SusluTrendler`, `Perdearkasi-Yorumlar`,
`Serzenisler`) kalite açısından gerekli görülmediği için alınmıyor.

## 2. Ön eğitim: İngilizce (%50)

İngilizcede veri çok bol olduğu için tekrar yapılmaz; her bayt yeni veridir. Beş kaynağın hepsi
yüksek kaliteli olduğu için hepsi kaldı, yalnızca miktarları küçüldü.

| Alan | Veri seti | Alt küme | Alınacak | ~Boyut | Lisans |
|---|---|---|---|---:|---|
| Eğitici web | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT` | Rastgele | 3 GB | ODC-By 1.0 |
| Sentetik ders kitabı | [HuggingFaceTB/cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) | `openstax`, `khanacademy`, `wikihow`, `stories`, `stanford`, `auto_math_text` | Alt kümelerden dengeli | 1,25 GB | Apache 2.0 |
| Ansiklopedi | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | `20231101.en` | Rastgele | 1,5 GB | CC BY-SA 3.0 / GFDL |
| Klasik kitaplar | [manu/project_gutenberg](https://huggingface.co/datasets/manu/project_gutenberg) | `en` | Rastgele | 0,5 GB | Kamu malı² |
| Matematik | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `finemath-4plus` | Rastgele | 0,5 GB | ODC-By 1.0 |
| **Toplam** | | | | **~6,75 GB** | |

² Kitaplar ABD'de kamu malı. Project Gutenberg başlık ve dipnotları (lisans metni) temizlikte silinir.

## 3. Ön eğitim ayrıntıları

### Karışım ve soğuma

- Örnekleyici iki dil de mevcutsa uzun vadede %50 Türkçe ve %50 İngilizce metin baytı hedefler.
  Tek batch içindeki oranlar değişebilir.
- **Soğuma (cooldown):** WSD programının son ~%10'unda yüksek kaliteli kaynakların payı artırılır
  (Vikipedi, FinePDFs-Edu, popüler bilim, matematik, Cosmopedia), dil oranı korunur.

### İndirme ve saklama

- Hiçbir veri seti tam indirilmez. Büyük setler **akışla** okunur, karıştırılır ve hedef boyuta
  ulaşınca durulur.
- FineWeb2-HQ dosyalarında belge başına 768 boyutlu gömme vektörleri de var; yalnızca `text`
  sütunu okunmalı. Bu çalışmazsa dosyalar tek tek indirilip metni alındıktan sonra silinir.
- **ForumSohbetleri** `datasets` ile değil, `.jsonl` dosyaları satır satır Python'un JSON
  okuyucusuyla okunur. pyarrow'un JSON okuyucusu (`datasets` bunu kullanıyor) 1 MiB'ten uzun
  satırları blok boyutu ne olursa olsun okuyamıyor (`CAPACITY: … document that big`) ve tek bir
  satır bütün dosyayı durduruyor. `donanimhaber`'in ilk dosyasında 78.393 konudan 3'ü (en uzunu
  2.097 mesaj, 1,5 MB) bu sınırı aşıyor. Pilot bu satırlara ulaşmadan durduğu için etkilenmedi.
- Temizlenmiş metin `uint8` bayt dosyalarına, belge sınırları `uint64` dizin dosyasına yazılır.
  Her dosya tek bir kaynağa aittir; karışım oranları eğitimde ayarlanabilir.
- Diskte ~11,65 GB. Google Drive'ın ücretsiz 15 GB alanına sığar (ham indirme dosyaları ayrıca
  ~5–7 GB tutar; işlemeden sonra silinebilir).

```python
from datasets import load_dataset

ds = load_dataset("epfml/FineWeb2-HQ", "tur_Latn", split="train", streaming=True, columns=["text"])
ds = ds.shuffle(seed=42, buffer_size=256)  # file order; rows: byte_shuffle (~64 MB of text)
for example in byte_shuffle(ds, SHUFFLE_BYTES):
    ...  # clean, convert to bytes, write shard; stop at target size
```

### Temizlik

1. Unicode NFC, boşluk ve satır sonu düzeltme.
2. Çok kısa (< 50 kelime) ve çok tekrarlı belgeleri ele.
3. Kaynaklar arası birebir tekrarları ayıkla (büyük-küçük harf, noktalama ve boşluk farkı önemsiz).
4. Sentetik setlerde üretici ön sözlerini ve dili karışmış cümleleri temizle.
5. Project Gutenberg başlık ve dipnotlarını sil.
6. Değerlendirme setleriyle çakışan belgeleri ele.
7. Her kaynaktan ~1 MB ayrılmış doğrulama kümesi bırak.

### Gerçek sayıların ölçülmesi

Vikipedi, FinePDFs-Edu ve Wikisource'un Türkçe boyutları sayfalarda verilmiyor. Veri hattı ilk
çalıştığında her kaynağın gerçek boyutunu raporlar; eksik kalırsa fark FineWeb2-HQ (Türkçe) ve
FineWeb-Edu'dan (İngilizce) tamamlanır.

### Kod

```
src/mozaik/data/
├── sources.py    # kaynak kaydı: HF kimliği, alt küme, dil, boyut, tur, biçimlendirici
├── cleaning.py   # NFC, boşluk, kısa/tekrarlı belge filtresi, Gutenberg ve sentetik ön söz temizliği
├── dedup.py      # tam tekrar: sözcük dizisinin karması (yakın tekrar ayıklaması kaldırıldı)
├── parallel.py   # işleme işçileri: temizlik ve tekrar anahtarı paralel, kararlar sırayla
├── shards.py     # .bin (uint8) + .idx (uint64) yazıcı ve bellek eşlemeli okuyucu
├── loader.py     # ağırlıklı kaynak karışımı, <bos>…<eos> + blok düzenine paketleme (kelime sınırlı / sabit)
├── sft.py        # SFT kaynak uyarlayıcıları, konuşma doğrulama, SftDataset
├── identity.py   # Mozaik kimlik ve dil değiştirme konuşmaları (çekirdek set, elle genişletilecek)
├── integrity.py  # dosya özetleri ve boş alan denetimi
├── parts.py      # sıkıştırılmış parçalar, manifest ve kesintiden devam
├── raw.py        # kaynakların indirilmesi ve download.json
└── prepare.py    # 2. adım, işleme: ham → temizlik → tekrar ayıklama → bayt dosyaları + report.json
```

İşleme, çekirdek sayısını ve kullanılabilir belleği dikkate alır. `--workers N` ile işçi sayısı
sınırlanabilir. Temizlik ve tekrar anahtarı işçilere dağıtılır. Ana süreç belge sırasına göre
tekrarlara karar verir ve sonuçları yazar. Bekleyen görevlerin sayısı ve metin boyutu sınırlıdır.
Kuyruk hedefi 8–256 MiB arasında değişir. Tek bir uzun belge bu hedefi aşabilir.
[Düşük RAM ayarları ve yeni dosya düzeni](../egitim/optimizasyon.md) bu sınırları açıklar.

### Bellek

- **İndirme:** Her ön eğitim kaynağı ayrı bir alt süreçte iner. Akışla okuyan kütüphaneler (`datasets`,
  pyarrow) kullandıkları belleği işletim sistemine geri vermediği için tek süreçte bellek
  kaynaktan kaynağa birikiyordu; ilk tam veri denemesi Colab'ın 12 GB'ında ikinci kaynakta çöktü.
  Alt süreç bitince belleğin tamamı geri döner. Bir alt süreç ölürse (ör. bellek yetmezse)
  yalnızca o kaynak hatalı sayılır.
- **Karıştırma tamponu** satır sayısıyla değil boyutla sınırlıdır (~64 MB metin). 10.000 satırlık
  bir tampon, satırları kitap ya da PDF olan kaynaklarda GB'larca yer tutuyordu. Dosya sırası
  ayrıca `datasets` tarafından karıştırılır.
- Ölçüm (3 kaynak, ~1,4 GB metin, yerel parquet dosyaları, 2 çekirdek; gerçek indirme ve işleme
  kodu):

  | | Önce (v0.8.16) | Sonra |
  |---|---:|---:|
  | İndirme süresi | 53 sn | 55 sn |
  | İndirme, tepe RAM | ~2,9 GB, kaynaklar arası birikiyor | ~3,0 GB, her kaynak sonrası ~0,3 GB |
  | İşleme süresi | 265 sn | **60 sn** |
  | İşleme, tepe RAM | 3,2 GB | **1,2 GB** |

  İndirmedeki tepenin çoğu ~500 KB'lık belgelerden oluşan kaynaktan ve `datasets`'in okuma
  biçiminden geliyor (aynı dosyalar doğrudan pyarrow ile ~0,5 GB). İndirmedeki kazanç birikmenin
  bitmesi: tepe artık tek bir kaynağın tepesi kadar. `datasets`'in karıştırma tamponu 256 satır;
  daha küçüğü (ör. 1 satır) indirmeyi ~3 kat yavaşlatıyordu. İki işleme de aynı çıktıyı verdi.

### Tekrar ayıklama: neden yalnızca birebir tekrar

İlk sürümde birebir tekrarların yanında yakın tekrarlar da (MinHash LSH, ~%70 benzerlik)
ayıklanıyordu. Pilot verisinde ölçülen sonuç (`report.json`, kaynak başına atılan belge oranı):

| Kaynak | Tekrar | Temizlik | Kaynak | Tekrar | Temizlik |
|---|---:|---:|---|---:|---:|
| `fineweb2_hq_tr` | %0,1 | %0,5 | `fineweb_edu_en` | %0,1 | %0,0 |
| `wiki_tr` | %0,5 | %18,0 | `wiki_en` | %1,4 | %20,0 |
| `finepdfs_edu_tr` | %0,0 | %5,4 | `cosmopedia_en` | %0,0 | %0,7 |
| `havadis` | %1,6 | %2,3 | `gutenberg_en` | %0,7 | %0,0 |
| `forum_tr` | %0,4 | %4,6 | `finemath_en` | %0,1 | %8,6 |
| `ozenli_kultur` | %2,3 | %2,6 | `ozenli_tekno` | %1,1 | %0,4 |
| `ozenli_gezi` | %2,0 | %0,9 | `ozenli_kose` | %1,9 | %0,1 |
| `ozenli_bilim` | %0,3 | %0,3 | `ozenli_masal` | %1,0 | %0,0 |
| `wikisource_tr` | %0,1 | %28,6 | `recipes_tr` | %0,0 | %1,3 |
| `bilge_math` | %0,0 | %0,1 | `bilge_stories` | %0,0 | %0,0 |

Tekrar ayıklama verinin yalnızca ~%0,5'ini attı. Büyük kaynaklar yayımlayanları tarafından zaten
ayıklanmış: FineWeb2 (FineWeb2-HQ'nin temeli) ve FineWeb-Edu MinHash ile; Vikipedi'de her madde bir
kez bulunuyor; sentetik setlerde tekrar beklenmiyor. Buna karşılık MinHash işleme süresinin tahminen
~%60–70'ini ve belleğin çoğunu (tam veride ~10–14 GB) harcıyordu. Bu yüzden kaldırıldı; birebir
tekrar ayıklaması (tam veride ~1 GB) kaldı. Kaçan tek şey, aynı haberin biraz farklı yazılmış hali
gibi çok benzer ama aynı olmayan belgeler; payları Havadis, forumlar ve Özenli Derlem'de birkaç
yüzdeyle sınırlı. Temizlikteki yüksek oranlar (Vikipedi, Wikisource) çoğunlukla 50 sözcükten kısa
sayfalardır.

İndirme ve işleme ayrı adımlardır (`scripts/data/download.py`, `scripts/data/process.py`). Ham veri
kaynakta geldiği gibi (yalnızca metin alanları seçilmiş) saklanır; böylece temizlik ya da tekrar
ayıklama ayarı değişince yeniden indirmeden tekrar işlenebilir. Temizlik ve ayıklama metnin bir
kısmını eleyeceği için indirme hedefin 1,4 katını alır (`--overfetch`).

- `report.json` içindeki `seen_bytes` bütçesi benzersiz bayt ve tur sayısından türetilir.
  Her iki dil varsa toplam bütçe diller arasında eşit, dil içinde kaynak hacimleriyle orantılı dağılır.
- İndirmede ham dosyası tamamlanmış, işlemede `<ad>.done` ile işaretlenmiş kaynaklar atlanır; yarıda kalan adım yeniden çalıştırılınca devam eder.
  Yeniden başlatmada tamamlanan kaynakların `.hash` anahtarları geçici SQLite tablosuna yüklenir.
- Colab'da indirildi: FineWeb2-HQ (`columns=["text"]` ile), BILGE-Wiki, FinePDFs-Edu, Havadis.
- Hub sayfalarından kontrol edildi (27 Aralık 2026): ForumSohbetleri ve OzenliDerlem alt kümeleri
  config adıyla yüklenir (ForumSohbetleri'nde 11 forum; OzenliDerlem'de `PopulerBilim`), diğer
  kaynakların config, bölüm ve `text` sütunları. Wikisource'un Türkçe bölümü 7,2 bin metin.
- Hâlâ doğrulanacak: BILGE-Wiki için `quality_score` eşiği (varsayılan: filtre yok), SFT setlerinin
  sütun adları. Bir kaynak inemezse indirme diğerleriyle devam eder ve hatayı `download.json`'a yazar.

## 4. Sohbet eğitimi (SFT)

Hedef: **~50 bin konuşma**, ~%50 Türkçe, ~%50 İngilizce; toplam ~150–200 MB. Araç çağrısı
(tool calling), kod ve uzun akıl yürütme verisi elenir.

### Türkçe (~25 bin)

| Veri seti | Boyut | Alınacak | Lisans | Neden |
|---|---:|---:|---|---|
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 204 bin (tüm diller) | Türkçenin tamamı | Apache 2.0 | İnsan yazımı soru-cevap. `language_code == "tur"`. |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | 135 bin mesaj | `lang == "tr"` ağaçlarının tamamı | Apache 2.0 | Çok turlu, insan yazımı görünüyor. |
| [SoAp9035/everyday-conversations-tur](https://huggingface.co/datasets/SoAp9035/everyday-conversations-tur) | 3.000 | Tamamı | Apache 2.0 | Günlük sohbet, 6–8 mesaj. |
| [emreseyhan/Turkish-customer-service-conversations](https://huggingface.co/datasets/emreseyhan/Turkish-customer-service-conversations) | 2.695 | Tamamı | CC BY 4.0 | Çağrı merkezi diyalogları, 2–17 mesaj. |
| [MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) | 99.847 | ~6 bin | Apache 2.0 (atıf ister) | Çok turlu, 18 kategori. Araç, kod ve `reasoning_content` atılır. |
| [cisimcik/turkish-chat-max-25k](https://huggingface.co/datasets/cisimcik/turkish-chat-max-25k) | 24.543 | ~3 bin | Apache 2.0 | Özetleme, çeviri, yaratıcı yazı, sohbet. |
| [akoksal/muri-it](https://huggingface.co/datasets/akoksal/muri-it) | 18.010 Türkçe | ~3 bin | Apache 2.0 | İnsan yazımı metinden ters talimat. `language == "tur"`. |
| [Quardo/wikipedia-turkish-qa-v2](https://huggingface.co/datasets/Quardo/wikipedia-turkish-qa-v2) | 63.777 makale | ~3 bin soru-cevap | WTFPL | Vikipedi'den bilgi soruları (o3-mini ile üretilmiş; elden geçirilmeli). |
| [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | 74,8 bin | `instruction`'dan ~2 bin | CC BY 4.0 | Yemek tarifi isteği ve cevabı. |
| [nisancoskun/turkish_general_knowledge_qa](https://huggingface.co/datasets/nisancoskun/turkish_general_knowledge_qa) | 1.000 | Tamamı | MIT | Genel kültür. |
| [ritterlich/tr-alignment-dataset](https://huggingface.co/datasets/ritterlich/tr-alignment-dataset) | 9,93 bin | ~2 bin (`chosen`) | Apache 2.0 | Güvenlik; uydurma bilgi yerine "bilmiyorum" demek. |

### İngilizce (~25 bin)

| Veri seti | Boyut | Alınacak | Lisans | Neden |
|---|---:|---:|---|---|
| [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | 485 bin | ~15 bin | Apache 2.0 | 1B altı modeller için hazırlanmış sohbet karışımı. |
| [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 15 bin | ~4 bin | CC BY-SA 3.0 | İnsan yazımı, 8 görev türü. |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | 135 bin mesaj | `lang == "en"`'den ~4 bin konuşma | Apache 2.0 | Çok turlu. |
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 204 bin | İngilizceden ~2 bin | Apache 2.0 | İnsan yazımı. |

### İki dilli (her ikisinde)

| Veri | Alınacak | Neden |
|---|---:|---|
| **Mozaik kimlik seti** (kendimiz) | ~1–2 bin | Modelin adı, kişiliği ve üslubu; Türkçe ve İngilizce. |
| **Dil değiştirme örnekleri** (kendimiz) | ~500 | "Bunu İngilizceye çevir", kullanıcının dilinde cevap verme. |

### Elenenler

| Veri seti | Neden |
|---|---|
| Human-Convs/Bluesky-Turkish-Multi-Turn-Conversations | Lisans yok; gerçek kişilerin mesajları, anonimleştirme belirtilmemiş. |
| kategosari/KI_turkish_conversation | Lisans ve kaynak belirtilmemiş. |
| sixfingerdev/turkish-qa-multi-dialog-dataset | Lisans geri çekilmiş. |
| barandinho/turkish-short-stories | Lisans yok; kazınmış, 28 hikâye. |
| Uunan/turkish-cuisine-qa | CC BY-NC 4.0, Apache 2.0 hedefiyle uyumsuz. |
| furkanunluturk/turkce-atasozleri | GPL-3.0, Apache 2.0 hedefiyle uyumsuz. |
| mertbozkurt/turkish-recipe | Kazınmış; yerine Ethosoft seçildi. |
| moganai/lavoir-dialogues-tr | Sohbet değil, sınıflandırma verisi. |

### SFT hazırlama kuralları

- Sohbet şablonu ve blok hizalaması: [tokenizer.md](tokenizer.md#sohbet-şablonu).
- Kayıp yalnızca asistan mesajlarında hesaplanır.
- 24.576 baytı aşan konuşmalar kesilmez, elenir; eğitimde blok düzenine dizilince bağlama
  (kelime sınırlı bloklarda 24.576, sabit bloklarda 16.384 konum) sığmayanlar da elenir.
- Sistem mesajları ve akıl yürütme alanları atılır; yerine kısa, sabit bir Mozaik sistem mesajı konur.
- Model, kullanıcının yazdığı dilde cevap verir.

## 5. Değerlendirme (eğitimde kullanılmaz)

| Veri seti | Dil | Ölçtüğü |
|---|---|---|
| [BILGEM-AI/ARC-Challenge-TR](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR) | TR | Bilim soruları |
| [BILGEM-AI/Hellaswag-TR](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR) | TR | Sağduyu |
| [BILGEM-AI/PIQA-TR](https://huggingface.co/datasets/BILGEM-AI/PIQA-TR) | TR | Fiziksel sağduyu |
| [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) | TR, EN | Okuduğunu anlama (`tur_Latn`, `eng_Latn`) |

Ana ölçüt **bayt başına bit (BPB)**: her kaynağın ayrılmış doğrulama kümesi üzerinde, dil ve kaynak
bazında raporlanır.

## Lisans notu

- **CC BY-SA** kaynaklar (OzenliDerlem, Havadis, ForumSohbetleri, Vikipedi, Wikisource, Dolly)
  atıf ve "aynı lisansla paylaş" şartı taşır. Bu verilerle eğitilmiş ağırlıkların bu şarta tabi
  olup olmadığı hukuken net değil; yaygın uygulama atıf vermektir.
- **ODC-By** kaynaklar Common Crawl kullanım şartlarına da tabidir.
- Hukuki danışmanlık değildir; ticari kullanımda bir uzmana danışılmalı.
