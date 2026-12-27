# Veri Setleri

Seslem-300M **iki dilli** bir modeldir: verinin **%70'i Türkçe, %30'u İngilizce**. Eğitim bütçesi
**parametre başına 20 token**, yani 296M × 20 ≈ **6 milyar token** (hece). Her dilde tek bir dev
web derlemi yerine çok sayıda farklı alandan seçilmiş parçalar kullanılır.

> Bağlantılar, lisanslar ve boyutlar 27 Aralık 2026'da veri seti sayfalarından kontrol edildi.
> Kullanmadan önce lisansı tekrar kontrol edin. Kullanılan her set `ATTRIBUTION.md`'ye
> lisansıyla birlikte yazılmalıdır.

## Özet

| | Türkçe | İngilizce | Toplam |
|---|---:|---:|---:|
| Pay | %70 | %30 | %100 |
| Eğitimde görülen token | ~4,2 milyar | ~1,8 milyar | **~6 milyar** |
| Benzersiz token | ~3,45 milyar | ~1,8 milyar | ~5,25 milyar |
| Ham metin | ~7,4 GB | ~6 GB | **~13,4 GB** |
| Sıkıştırılmış indirme | ~3,3 GB | ~2,7 GB | ~6 GB |
| Tokenize çıktı (`uint16`) | ~6,9 GB | ~3,6 GB | **~10,5 GB** |
| Kaynak sayısı | 15 | 5 | 20 |

- Token = hece. Türkçe: kelime başına ~3,2 hece, 1 MB ≈ 470 bin hece. İngilizce: kelime başına
  ~1,8 hece, 1 GB ≈ 300M hece (tahmin; pilotta ölçülecek).
- Parametre başına 20 hece, BPE cinsinden kabaca ~11 tokene denk gelir (1 BPE tokeni ≈ 1,8 hece).
- Pilot: aynı karışımdan ~250 MB (~120M token).

## 1. Ön eğitim: Türkçe (%70)

| Alan | Veri seti | Alt küme | Alınacak | ~Boyut | ~Hece | Tur | Lisans |
|---|---|---|---|---:|---:|---:|---|
| Genel web (kaliteli) | [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | `tur_Latn` | Rastgele ~1M belge | 3,3 GB | 1,55B | 1 | ODC-By 1.0 |
| Ansiklopedi | [BILGEM-AI/BILGE-Wiki-Tr-Plus](https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus) | — | `quality_score`'u en yüksek ~200 bin madde | 600 MB | 280M | 2 | CC BY 4.0¹ |
| Eğitici belgeler | [HuggingFaceFW/finepdfs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | `tur_Latn` | ~500 MB | 500 MB | 235M | 2 | ODC-By 1.0 |
| Haber | [turkish-nlp-suite/Havadis](https://huggingface.co/datasets/turkish-nlp-suite/Havadis) | — | Rastgele ~150 bin haber | 600 MB | 280M | 1 | CC BY-SA 4.0 |
| Forum sohbetleri | [turkish-nlp-suite/ForumSohbetleri](https://huggingface.co/datasets/turkish-nlp-suite/ForumSohbetleri) | 11 forumdan dengeli | ~120 bin konu | 600 MB | 280M | 1 | CC BY-SA 4.0 |
| Kültür ve sanat | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `KulturHaritasi` | ~80 bin yazı | 300 MB | 140M | 1 | CC BY-SA 4.0 |
| Teknoloji | OzenliDerlem | `TeknoYazilar` | ~85 bin yazı | 200 MB | 94M | 1 | CC BY-SA 4.0 |
| Gezi yazıları | OzenliDerlem | `GeziNotlari` | Tamamı (33 bin) | 173 MB | 67M | 1 | CC BY-SA 4.0 |
| Popüler bilim | OzenliDerlem | `PopularBilim` | Tamamı (23 bin) | 97 MB | 35M | 2 | CC BY-SA 4.0 |
| Köşe yazıları | OzenliDerlem | `YazarinKaleminden` | Tamamı (75 bin) | ~60 MB | 26M | 1 | CC BY-SA 4.0 |
| Masallar | OzenliDerlem | `MasalMasal` | Tamamı (2,6 bin) | 9 MB | 3M | 2 | CC BY-SA 4.0 |
| Klasik metinler | [wikimedia/wikisource](https://huggingface.co/datasets/wikimedia/wikisource) | `20231201.tr` | Tamamı (7,2 bin metin) | ölçülecek | ölçülecek | 2 | CC BY-SA 3.0 / GFDL |
| Sentetik hikâye | [BILGEM-AI/BILGE-Synthetic-Stories](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Stories) | — | ~90 bin hikâye | 500 MB | 235M | 1 | Apache 2.0 |
| Sentetik matematik | [BILGEM-AI/BILGE-Synthetic-Math](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Math) | — | ~110 bin anlatım | 400 MB | 190M | 2 | Apache 2.0 |
| Yemek tarifleri | [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | `structured` | Tamamı (74,8 bin tarif) | ~60 MB | 28M | 1 | CC BY 4.0 |
| **Toplam** | | | | **~7,4 GB** | **~3,45B** | | |

Tekrarlarla görülen: 3,45B + 0,74B (2 turlu kaynaklar) ≈ **4,2B**.

¹ Kartta CC BY 4.0 yazıyor, ama metin Vikipedi'den geldiği için asıl lisans CC BY-SA.

OzenliDerlem'in diğer alt kümeleri (`ViralMedya`, `SusluTrendler`, `Perdearkasi-Yorumlar`,
`Serzenisler`) kalite açısından gerekli görülmediği için alınmıyor.

## 2. Ön eğitim: İngilizce (%30)

İngilizcede veri çok bol olduğu için tekrar yapılmaz; her token yeni veridir.

| Alan | Veri seti | Alt küme | Alınacak | ~Boyut | ~Hece | Lisans |
|---|---|---|---|---:|---:|---|
| Eğitici web | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT` | Rastgele ~2,5 GB | 2,5 GB | 750M | ODC-By 1.0 |
| Sentetik ders kitabı | [HuggingFaceTB/cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) | `openstax`, `khanacademy`, `wikihow`, `stories`, `stanford` | Alt kümelerden dengeli ~1,2 GB | 1,2 GB | 360M | Apache 2.0 |
| Ansiklopedi | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | `20231101.en` | Rastgele ~1 GB | 1 GB | 300M | CC BY-SA 3.0 / GFDL |
| Klasik kitaplar | [manu/project_gutenberg](https://huggingface.co/datasets/manu/project_gutenberg) | `en` | Rastgele ~0,7 GB | 0,7 GB | 210M | Kamu malı² |
| Matematik | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `finemath-4plus` | Rastgele ~0,6 GB | 0,6 GB | 180M | ODC-By 1.0 |
| **Toplam** | | | | **~6 GB** | **~1,8B** | |

² Kitaplar ABD'de kamu malı. Project Gutenberg başlık ve dipnotları (lisans metni) temizlikte silinir.

## 3. Ön eğitim ayrıntıları

### Karışım ve soğuma

- Eğitim boyunca her batch ~%70 Türkçe, ~%30 İngilizce olacak şekilde örneklenir.
- **Soğuma (cooldown):** WSD programının son ~%10'unda yüksek kaliteli kaynakların payı artırılır
  (Vikipedi, FinePDFs-Edu, popüler bilim, matematik, Cosmopedia), dil oranı korunur.

### İndirme ve saklama

- Hiçbir veri seti tam indirilmez. Büyük setler **akışla** okunur, karıştırılır ve hedef boyuta
  ulaşınca durulur.
- FineWeb2-HQ dosyalarında belge başına 768 boyutlu gömme vektörleri de var; yalnızca `text`
  sütunu okunmalı. Bu çalışmazsa dosyalar tek tek indirilip metni alındıktan sonra silinir.
- Ham metin saklanmaz; doğrudan tokenize edilip `uint16` parçalarına yazılır. Her parça tek bir
  kaynağa aittir, böylece karışım oranları eğitimde ayarlanabilir.
- Tokenize çıktı ~10,5 GB; Google Drive'ın ücretsiz 15 GB alanına sığar.

```python
from datasets import load_dataset

ds = load_dataset("epfml/FineWeb2-HQ", "tur_Latn", split="train", streaming=True, columns=["text"])
ds = ds.shuffle(seed=42, buffer_size=10_000)
for ornek in ds:
    ...  # temizle, tokenize et, parçaya yaz; hedef boyuta ulaşınca dur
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

Hece tahminleri ±%30 sapabilir. Veri hattı ilk çalıştığında her kaynağın gerçek hece sayısını
raporlar. Toplam 6 milyarın altında kalırsa fark FineWeb2-HQ (Türkçe) ve FineWeb-Edu'dan
(İngilizce) tamamlanır.

## 4. Sohbet eğitimi (SFT)

Hedef: **~50 bin konuşma**, ~%70 Türkçe, ~%30 İngilizce. Araç çağrısı (tool calling), kod ve
uzun akıl yürütme verisi elenir.

### Türkçe (~35 bin)

| Veri seti | Boyut | Alınacak | Lisans | Neden |
|---|---:|---:|---|---|
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 204 bin (tüm diller) | Türkçenin tamamı | Apache 2.0 | İnsan yazımı soru-cevap. `language_code == "tur"`. |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | 135 bin mesaj | `lang == "tr"` ağaçlarının tamamı | Apache 2.0 | Çok turlu, insan yazımı görünüyor. |
| [SoAp9035/everyday-conversations-tur](https://huggingface.co/datasets/SoAp9035/everyday-conversations-tur) | 3.000 | Tamamı | Apache 2.0 | Günlük sohbet, 6–8 mesaj. |
| [emreseyhan/Turkish-customer-service-conversations](https://huggingface.co/datasets/emreseyhan/Turkish-customer-service-conversations) | 2.695 | Tamamı | CC BY 4.0 | Çağrı merkezi diyalogları, 2–17 mesaj. |
| [MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) | 99.847 | ~10 bin | Apache 2.0 (atıf ister) | Çok turlu, 18 kategori. Araç, kod ve `reasoning_content` atılır. |
| [cisimcik/turkish-chat-max-25k](https://huggingface.co/datasets/cisimcik/turkish-chat-max-25k) | 24.543 | ~5 bin | Apache 2.0 | Özetleme, çeviri, yaratıcı yazı, sohbet. |
| [akoksal/muri-it](https://huggingface.co/datasets/akoksal/muri-it) | 18.010 Türkçe | ~5 bin | Apache 2.0 | İnsan yazımı metinden ters talimat. `language == "tur"`. |
| [Quardo/wikipedia-turkish-qa-v2](https://huggingface.co/datasets/Quardo/wikipedia-turkish-qa-v2) | 63.777 makale | ~3 bin soru-cevap | WTFPL | Vikipedi'den bilgi soruları (o3-mini ile üretilmiş; elden geçirilmeli). |
| [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | 74,8 bin | `instruction`'dan ~2 bin | CC BY 4.0 | Yemek tarifi isteği ve cevabı. |
| [nisancoskun/turkish_general_knowledge_qa](https://huggingface.co/datasets/nisancoskun/turkish_general_knowledge_qa) | 1.000 | Tamamı | MIT | Genel kültür. |
| [ritterlich/tr-alignment-dataset](https://huggingface.co/datasets/ritterlich/tr-alignment-dataset) | 9,93 bin | ~2 bin (`chosen`) | Apache 2.0 | Güvenlik; uydurma bilgi yerine "bilmiyorum" demek. |

### İngilizce (~15 bin)

| Veri seti | Boyut | Alınacak | Lisans | Neden |
|---|---:|---:|---|---|
| [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | 485 bin | ~8 bin | Apache 2.0 | 1B altı modeller için hazırlanmış sohbet karışımı. |
| [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 15 bin | ~3 bin | CC BY-SA 3.0 | İnsan yazımı, 8 görev türü. |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | 135 bin mesaj | `lang == "en"`'den ~3 bin konuşma | Apache 2.0 | Çok turlu. |
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 204 bin | İngilizceden ~1 bin | Apache 2.0 | İnsan yazımı. |

### İki dilli (her ikisinde)

| Veri | Alınacak | Neden |
|---|---:|---|
| **Seslem kimlik seti** (kendimiz) | ~1–2 bin | Modelin adı, kişiliği ve üslubu; Türkçe ve İngilizce. |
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
- 8.192 heceyi aşan konuşmalar kesilmez, elenir.
- Sistem mesajları ve akıl yürütme alanları atılır; yerine kısa, sabit bir Seslem sistem mesajı konur.
- Model, kullanıcının yazdığı dilde cevap verir.

## 5. Değerlendirme (eğitimde kullanılmaz)

| Veri seti | Dil | Ölçtüğü |
|---|---|---|
| [BILGEM-AI/ARC-Challenge-TR](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR) | TR | Bilim soruları |
| [BILGEM-AI/Hellaswag-TR](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR) | TR | Sağduyu |
| [BILGEM-AI/PIQA-TR](https://huggingface.co/datasets/BILGEM-AI/PIQA-TR) | TR | Fiziksel sağduyu |
| [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) | TR, EN | Okuduğunu anlama (`tur_Latn`, `eng_Latn`) |

Aynı soruların Türkçe ve İngilizce sürümleri, iki dil arasındaki farkı ölçmek için de kullanılır.
Ana ölçüt **bayt başına bit (BPB)**: her kaynağın ayrılmış doğrulama kümesi üzerinde.

## Lisans notu

- **CC BY-SA** kaynaklar (OzenliDerlem, Havadis, ForumSohbetleri, Vikipedi, Wikisource, Dolly)
  atıf ve "aynı lisansla paylaş" şartı taşır. Bu verilerle eğitilmiş ağırlıkların bu şarta tabi
  olup olmadığı hukuken net değil; yaygın uygulama atıf vermektir.
- **ODC-By** kaynaklar Common Crawl kullanım şartlarına da tabidir.
- Hukuki danışmanlık değildir; ticari kullanımda bir uzmana danışılmalı.
