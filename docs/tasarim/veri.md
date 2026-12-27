# Veri Setleri

Mozaik-300M **iki dilli** bir modeldir: eğitimde görülen baytların **%50'si Türkçe, %50'si
İngilizce**. Toplam bütçe **parametre başına ~90 bayt**, yani 295M × 90 ≈ **~26,7 milyar bayt**.
Her dilde tek bir dev web derlemi yerine çok sayıda farklı alandan seçilmiş parçalar kullanılır.

> Bağlantılar, lisanslar ve boyutlar 27 Aralık 2026'da veri seti sayfalarından kontrol edildi.
> Kullanmadan önce lisansı tekrar kontrol edin. Kullanılan her set `ATTRIBUTION.md`'ye
> lisansıyla birlikte yazılmalıdır.

## Özet

| | Türkçe | İngilizce | Toplam |
|---|---:|---:|---:|
| Pay (görülen bayt) | %50 | %50 | %100 |
| Eğitimde görülen | ~13,4 milyar bayt | ~13,3 milyar bayt | **~26,7 milyar bayt** |
| Benzersiz metin | ~11,1 GB | ~13,3 GB | **~24,4 GB** |
| Sıkıştırılmış indirme | ~4,9 GB | ~5,9 GB | ~10,8 GB |
| Diskte (`uint8` + dizin) | ~11,1 GB | ~13,3 GB | **~24,4 GB** |
| Kaynak sayısı | 15 | 5 | 20 |

- Token = bayt; metnin boyutu doğrudan token sayısıdır (1 GB ≈ 1 milyar bayt).
- **Bütçe:** Parametre başına ~90 bayt. Bilgi miktarı olarak parametre başına ~40 heceye ya da
  ~20 BPE tokenine (Chinchilla oranı) denk gelir.
- Pilot: aynı karışımdan ~2 GB (parametre başına ~90 bayt); bkz. [pilot.md](../egitim/pilot.md).

## 1. Ön eğitim: Türkçe (%50)

| Alan | Veri seti | Alt küme | Alınacak | ~Boyut | Tur | Lisans |
|---|---|---|---|---:|---:|---|
| Genel web (kaliteli) | [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | `tur_Latn` | Rastgele ~1,5M belge | 4,7 GB | 1 | ODC-By 1.0 |
| Ansiklopedi | [BILGEM-AI/BILGE-Wiki-Tr-Plus](https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus) | — | `quality_score`'a göre en iyiler | 800 MB³ | 2 | CC BY 4.0¹ |
| Eğitici belgeler | [HuggingFaceFW/finepdfs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | `tur_Latn` | ~900 MB | 900 MB³ | 2 | ODC-By 1.0 |
| Haber | [turkish-nlp-suite/Havadis](https://huggingface.co/datasets/turkish-nlp-suite/Havadis) | — | Rastgele ~260 bin haber | 1 GB | 1 | CC BY-SA 4.0 |
| Forum sohbetleri | [turkish-nlp-suite/ForumSohbetleri](https://huggingface.co/datasets/turkish-nlp-suite/ForumSohbetleri) | 11 forumdan dengeli | ~200 bin konu | 1 GB | 1 | CC BY-SA 4.0 |
| Kültür ve sanat | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `KulturHaritasi` | Tamamı (133 bin) | 485 MB | 1 | CC BY-SA 4.0 |
| Teknoloji | OzenliDerlem | `TeknoYazilar` | Tamamı (161 bin) | 373 MB | 1 | CC BY-SA 4.0 |
| Gezi yazıları | OzenliDerlem | `GeziNotlari` | Tamamı (33 bin) | 173 MB | 1 | CC BY-SA 4.0 |
| Popüler bilim | OzenliDerlem | `PopularBilim` | Tamamı (23 bin) | 97 MB | 2 | CC BY-SA 4.0 |
| Köşe yazıları | OzenliDerlem | `YazarinKaleminden` | Tamamı (75 bin) | ~60 MB | 1 | CC BY-SA 4.0 |
| Masallar | OzenliDerlem | `MasalMasal` | Tamamı (2,6 bin) | 9 MB | 2 | CC BY-SA 4.0 |
| Klasik metinler | [wikimedia/wikisource](https://huggingface.co/datasets/wikimedia/wikisource) | `20231201.tr` | Tamamı (7,2 bin metin) | ölçülecek | 2 | CC BY-SA 3.0 / GFDL |
| Sentetik hikâye | [BILGEM-AI/BILGE-Synthetic-Stories](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Stories) | — | ~155 bin hikâye | 900 MB | 1 | Apache 2.0 |
| Sentetik matematik | [BILGEM-AI/BILGE-Synthetic-Math](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Math) | — | ~135 bin anlatım | 500 MB | 2 | Apache 2.0 |
| Yemek tarifleri | [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | `structured` | Tamamı (74,8 bin tarif) | ~60 MB | 1 | CC BY 4.0 |
| **Toplam** | | | | **~11,1 GB** | | |

Tekrarlarla görülen: 11,1 GB + 2,3 GB (2 turlu kaynaklar) ≈ **13,4 milyar bayt**.

³ Sayfada Türkçe alt kümenin boyutu verilmiyor; kaynak daha küçük çıkarsa fark FineWeb2-HQ'dan tamamlanır.

¹ Kartta CC BY 4.0 yazıyor, ama metin Vikipedi'den geldiği için asıl lisans CC BY-SA.

OzenliDerlem'in diğer alt kümeleri (`ViralMedya`, `SusluTrendler`, `Perdearkasi-Yorumlar`,
`Serzenisler`) kalite açısından gerekli görülmediği için alınmıyor.

## 2. Ön eğitim: İngilizce (%50)

İngilizcede veri çok bol olduğu için tekrar yapılmaz; her bayt yeni veridir.

| Alan | Veri seti | Alt küme | Alınacak | ~Boyut | Lisans |
|---|---|---|---|---:|---|
| Eğitici web | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT` | Rastgele | 6,5 GB | ODC-By 1.0 |
| Sentetik ders kitabı | [HuggingFaceTB/cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) | `openstax`, `khanacademy`, `wikihow`, `stories`, `stanford`, `auto_math_text` | Alt kümelerden dengeli | 2,5 GB | Apache 2.0 |
| Ansiklopedi | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | `20231101.en` | Rastgele | 2 GB | CC BY-SA 3.0 / GFDL |
| Klasik kitaplar | [manu/project_gutenberg](https://huggingface.co/datasets/manu/project_gutenberg) | `en` | Rastgele | 1,3 GB | Kamu malı² |
| Matematik | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `finemath-4plus` | Rastgele | 1 GB | ODC-By 1.0 |
| **Toplam** | | | | **~13,3 GB** | |

² Kitaplar ABD'de kamu malı. Project Gutenberg başlık ve dipnotları (lisans metni) temizlikte silinir.

## 3. Ön eğitim ayrıntıları

### Karışım ve soğuma

- Eğitim boyunca her batch ~%50 Türkçe, ~%50 İngilizce bayt içerecek şekilde örneklenir.
- **Soğuma (cooldown):** WSD programının son ~%10'unda yüksek kaliteli kaynakların payı artırılır
  (Vikipedi, FinePDFs-Edu, popüler bilim, matematik, Cosmopedia), dil oranı korunur.

### İndirme ve saklama

- Hiçbir veri seti tam indirilmez. Büyük setler **akışla** okunur, karıştırılır ve hedef boyuta
  ulaşınca durulur.
- FineWeb2-HQ dosyalarında belge başına 768 boyutlu gömme vektörleri de var; yalnızca `text`
  sütunu okunmalı. Bu çalışmazsa dosyalar tek tek indirilip metni alındıktan sonra silinir.
- Temizlenmiş metin `uint8` bayt dosyalarına, belge sınırları `uint64` dizin dosyasına yazılır.
  Her dosya tek bir kaynağa aittir; karışım oranları eğitimde ayarlanabilir.
- Diskte ~24,4 GB. Google Drive'ın ücretsiz 15 GB alanını aşar; eğitim makinelerinin diskinde
  ya da paylaşılan bir depolamada tutulmalıdır.

```python
from datasets import load_dataset

ds = load_dataset("epfml/FineWeb2-HQ", "tur_Latn", split="train", streaming=True, columns=["text"])
ds = ds.shuffle(seed=42, buffer_size=10_000)
for example in ds:
    ...  # clean, convert to bytes, write shard; stop at target size
```

### Temizlik

1. Unicode NFC, boşluk ve satır sonu düzeltme.
2. Çok kısa (< 50 kelime) ve çok tekrarlı belgeleri ele.
3. Kaynaklar arası tam ve yakın tekrarları MinHash ile ayıkla (ör. Havadis ile FineWeb2-HQ).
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
├── dedup.py      # tam tekrar (karma) + yakın tekrar (MinHash LSH, ~0,7 benzerlik)
├── shards.py     # .bin (uint8) + .idx (uint64) yazıcı ve bellek eşlemeli okuyucu
├── loader.py     # ağırlıklı kaynak karışımı, <bos>…<eos> + 16'ya hizalı paketleme
├── sft.py        # SFT kaynak uyarlayıcıları, konuşma doğrulama, SftDataset
├── identity.py   # Mozaik kimlik ve dil değiştirme konuşmaları (çekirdek set, elle genişletilecek)
├── raw.py        # 1. adım, indirme: akış → ham .jsonl.gz + download.json
└── prepare.py    # 2. adım, işleme: ham → temizlik → tekrar ayıklama → bayt dosyaları + report.json
```

İndirme ve işleme ayrı adımlardır (`scripts/data/download.py`, `scripts/data/process.py`). Ham veri
kaynakta geldiği gibi (yalnızca metin alanları seçilmiş) saklanır; böylece temizlik ya da tekrar
ayıklama ayarı değişince yeniden indirmeden tekrar işlenebilir. Temizlik ve ayıklama metnin bir
kısmını eleyeceği için indirme hedefin 1,4 katını alır (`--overfetch`).

- Her kaynağın örnekleme ağırlığı `report.json`'daki `seen_bytes` (benzersiz bayt × tur) değeridir.
- İndirmede ham dosyası tamamlanmış, işlemede `<ad>.done` ile işaretlenmiş kaynaklar atlanır; yarıda kalan adım yeniden çalıştırılınca devam eder.
  (Tekrar ayıklama hafızası yeniden başlatmada sıfırlanır.)
- Doğrulanması gerekenler (ilk çalıştırmada): OzenliDerlem alt kümelerinin `data_dir` ile yüklenmesi,
  FineWeb2-HQ'da `columns=["text"]`, Wikisource'un Türkçe boyutu (koddaki 50 MB tahmindir),
  BILGE-Wiki için `quality_score` eşiği (varsayılan: filtre yok), SFT setlerinin sütun adları.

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
- 16.384 baytı aşan konuşmalar kesilmez, elenir.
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
