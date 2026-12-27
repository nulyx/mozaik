# Veri Setleri

Seslem'in ön eğitim (base) ve sohbet eğitimi (SFT) için kullanacağı Hugging Face veri setleri.

> Bağlantılar, lisanslar ve boyutlar 27 Aralık 2026'da veri seti sayfalarından kontrol edildi.
> Kullanmadan önce lisansı tekrar kontrol edin; sayfalar değişebilir.
> Kullanılan her set `ATTRIBUTION.md`'ye lisansıyla birlikte yazılmalıdır.

## 1. Ön eğitim (base)

### Türkçe

| Veri seti | Alt küme | Boyut | Lisans | Not |
|---|---|---|---|---|
| [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | `tur_Latn` | 95,1M belge, ~41,9 milyar kelime | ODC-By 1.0 + Common Crawl şartları | Ana web verisi. Dil içinde tekrar ayıklaması yapılmış. |
| [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | `tur_Latn` | 8,58M belge | ODC-By 1.0 + Common Crawl şartları | FineWeb-2'nin kalite sınıflandırıcısına göre en iyi %10'u. **Ana kaynak.** |
| [HuggingFaceFW/finepdfs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | `tur_Latn` | ~185 bin belge | ODC-By 1.0 + Common Crawl şartları | Eğitici PDF'ler (uzun, kaliteli metin). |
| [BILGEM-AI/BILGE-Wiki-Tr-Plus](https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus) | — | 618.557 madde | CC BY 4.0 (Vikipedi metni CC BY-SA) | Kasım 2025 Vikipedi dökümü, kalite skoru ve konu etiketiyle. |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | `20231101.tr` | ~535 bin madde | CC BY-SA 3.0 / GFDL | BILGE-Wiki'ye alternatif; ikisinden yalnızca biri kullanılmalı. |
| [BILGEM-AI/BILGE-Synthetic-Stories](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Stories) | — | ~2,87M satır, ~16,8 GB | Apache 2.0 | Sentetik Türkçe hikâyeler (27B modelle, Cosmopedia yöntemi). Bazı satırlarda İngilizce artıklar var; temizlenmeli. |
| [BILGEM-AI/BILGE-Synthetic-Math](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Math) | — | ~1,3M satır, 4,84 GB | Apache 2.0 | Sentetik Türkçe matematik anlatımları. |

### İngilizce (küçük pay)

| Veri seti | Lisans | Not |
|---|---|---|
| [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By 1.0 + Common Crawl şartları | Eğitici İngilizce web metni. |
| [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | ODC-By 1.0 + Common Crawl şartları | `finemath-4plus` alt kümesi önerilir. |

> ⚠️ Hece tokenizer'ı Türkçe için tasarlandı. İngilizce kelimeler Türkçe kurallarla hecelenir ve
> çoğu harf yedeğine düşer, yani İngilizce metin token olarak pahalıdır. İngilizce payını
> **%10'un altında** tutun ve pilotta token başına maliyetini ölçün.

### Önerilen karışım (20 milyar hece hedefi)

| Kaynak | Pay | ~Hece | Tur (epoch) |
|---|---:|---:|---:|
| FineWeb2-HQ `tur_Latn` | %55 | 11B | ~1 |
| FineWeb-2 `tur_Latn` (HQ dışından rastgele) | %15 | 3B | <1 |
| FinePDFs-Edu `tur_Latn` | %5 | 1B | 1–2 |
| BILGE-Wiki-Tr-Plus | %3 | 0,6B | ~2 |
| BILGE-Synthetic-Stories | %7 | 1,4B | <1 |
| BILGE-Synthetic-Math | %5 | 1B | <1 |
| FineWeb-Edu (İngilizce) | %7 | 1,4B | <1 |
| FineMath 4+ (İngilizce) | %3 | 0,6B | <1 |

- Hece sayıları tahmindir (Türkçede kelime başına ~3,2 hece). FineWeb2-HQ'nun Türkçe kelime
  sayısı sayfada verilmiyor. Belge başına FineWeb-2 ortalamasıyla (~440 kelime) hesaplanırsa
  ~3,8 milyar kelime, yani ~12 milyar hece eder. Gerçek sayıyı veri hattı ölçecek.
- **Soğuma (cooldown):** WSD programının son ~%10'luk azalma aşamasında HQ, Vikipedi,
  FinePDFs-Edu ve BILGE-Math'in payını artırın.
- **Pilot (20M):** Aynı karışımdan ~0,5 milyar hece.

### İndirme planı

Veri setlerinin tamamı **indirilmez**. FineWeb ailesinin tamamı terabaytlarca tutar; bize yalnızca
Türkçe alt kümeden, hedef hece sayısına yetecek kadarı gerekir. Akış (streaming) ile okunur,
hedefe ulaşınca durulur.

| Kaynak | Gereken hece | ~Kelime | ~Ham metin | ~İndirme |
|---|---:|---:|---:|---:|
| FineWeb2-HQ `tur_Latn` | 11B | 3,4B | 23 GB | ~10 GB |
| FineWeb-2 `tur_Latn` | 3B | 0,94B | 6,4 GB | ~3 GB |
| FinePDFs-Edu `tur_Latn` | 1B | 0,31B | 2,1 GB | ~1 GB |
| BILGE-Wiki-Tr-Plus | 0,3B (×2 tur) | 0,09B | 0,6 GB | ~0,3 GB |
| BILGE-Synthetic-Stories | 1,4B | 0,44B | 3 GB | ~1,3 GB |
| BILGE-Synthetic-Math | 1B | 0,31B | 2,1 GB | ~1 GB |
| FineWeb-Edu + FineMath (İngilizce) | 2B | ~0,6B | ~3,5 GB | ~1,5 GB |
| **Toplam** | **~20B** | | **~40 GB** | **~18–20 GB** |

- Hesap: kelime başına ~3,2 hece ve ~6,8 bayt (FineWeb-2 Türkçe: 284,5 GB / 41,9 milyar kelime).
  Sıkıştırılmış parquet, ham metnin ~%44'ü kadar yer tutuyor.
- **Pilot (0,5B hece):** ~1 GB indirme yeter.
- **FineWeb2-HQ:** Dosyalarda belge başına 768 boyutlu gömme vektörleri de var; yalnızca `text` sütunu
  okunmalı. Sütun seçimi akışta çalışmazsa dosyalar **tek tek** indirilip metni alındıktan sonra silinir.

```python
from datasets import load_dataset

ds = load_dataset("epfml/FineWeb2-HQ", "tur_Latn", split="train", streaming=True, columns=["text"])
for ornek in ds:
    ...  # tokenize et, parçaya yaz, hedefe ulaşınca dur
```

**Saklama:** Ham metin saklanmaz. Akıştan gelen metin hemen tokenize edilip `uint16` parçalarına
(ör. 1 milyar token = 2 GB) yazılır. Disk kullanımı her an küçük kalır.

| Çıktı | Boyut |
|---|---:|
| 20B hece, `uint16` | ~40 GB |
| 10B hece, `uint16` | ~20 GB |
| Pilot, 0,5B hece | ~1 GB |

> ⚠️ Google Drive'ın ücretsiz 15 GB alanı 20B hecelik çıktıya yetmez. Seçenekler: daha büyük bir
> Drive planı, ilk eğitimi 10B heceyle yapmak, ya da parçaları eğitim sırasında Colab diskine kopyalamak.

## 2. Sohbet eğitimi (SFT)

Hedef: **30–50 bin konuşma.** 300M'lik bir model için kısa, sade, çok turlu Türkçe sohbetler
en değerli veri. Araç çağrısı (tool calling), kod ve uzun akıl yürütme verisi elenir; model
bu boyutta bunları öğrenemez.

### Önerilen setler

| Veri seti | Boyut | Lisans | Biçim | Kullanım |
|---|---|---|---|---|
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 204 bin (tüm diller) | Apache 2.0 | Tek tur | `language_code == "tur"` satırlarının **tamamı**. İnsan yazımı. |
| [SoAp9035/everyday-conversations-tur](https://huggingface.co/datasets/SoAp9035/everyday-conversations-tur) | 3.000 | Apache 2.0 | Çok tur (6–8 mesaj) | **Tamamı.** Günlük sohbet. |
| [MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) | 99.847 | Apache 2.0 (atıf istiyor) | Çoğu çok tur | Araç içerenleri ve kodu ele, `reasoning_content`'i at; ~15–20 bin örnek. |
| [cisimcik/turkish-chat-max-25k](https://huggingface.co/datasets/cisimcik/turkish-chat-max-25k) | 24.543 | Apache 2.0 | Karışık | Araç ve kodu ele, akıl yürütmeyi at; ~5–10 bin örnek. |
| [SoAp9035/turkish_instructions](https://huggingface.co/datasets/SoAp9035/turkish_instructions) | 51,9 bin | Apache 2.0 | Tek tur | Çeviri gibi görünüyor; İngilizce artıkları ele, ~10 bin örnek. |
| [akoksal/muri-it](https://huggingface.co/datasets/akoksal/muri-it) | 18.010 Türkçe | Apache 2.0 | Tek tur | `language == "tur"`. İnsan yazımı metinden ters talimat; ~5 bin örnek. |
| [ritterlich/tr-alignment-dataset](https://huggingface.co/datasets/ritterlich/tr-alignment-dataset) | 9,93 bin | Apache 2.0 | Tercih (chosen/rejected) | Yalnızca `chosen` cevaplar; güvenlik ve uydurma bilgiye karşı ~2–3 bin örnek. |
| **Seslem kimlik seti** (kendimiz) | ~1–2 bin | Apache 2.0 | Çok tur | Modelin adı, kişiliği ve üslubu. Projeyi özgün yapan kısım. |

### İsteğe bağlı (dikkatli kullanın)

| Veri seti | Boyut | Lisans | Uyarı |
|---|---|---|---|
| [egenksban10/tohum-tr-talimat](https://huggingface.co/datasets/egenksban10/tohum-tr-talimat) | 156 bin | Apache 2.0 | Kart, bazı öğretmen model çıktılarının lisansının doğrulanmadığını söylüyor. |
| [AlicanKiraz0/Turkce-Atlas-Instruct](https://huggingface.co/datasets/AlicanKiraz0/Turkce-Atlas-Instruct) | 336 bin | MIT | Kart hak incelemesi yapılmadığını ve kişisel veri taraması gerektiğini söylüyor. |
| [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | 485 bin | Apache 2.0 | İngilizce; 1B altı modeller için hazırlanmış. Az miktarda (~2–5 bin) eklenebilir. |

### Elenenler

| Veri seti | Neden |
|---|---|
| moganai/lavoir-dialogues-tr | Sohbet değil, müşteri mesajı yönlendirme (sınıflandırma) verisi. |
| Araç çağrısı setleri (atasoglu, Toucan vb.) | 300M model için kapsam dışı. |

### SFT hazırlama kuralları

- Sohbet şablonu ve blok hizalaması: [tokenizer.md](tokenizer.md#sohbet-şablonu).
- Kayıp yalnızca asistan mesajlarında hesaplanır.
- 8.192 heceyi aşan konuşmalar kesilmez, elenir.
- Sistem mesajları ve akıl yürütme alanları atılır; yerine kısa, sabit bir Seslem sistem mesajı konur.

## 3. Değerlendirme (eğitimde kullanılmaz)

| Veri seti | Ölçtüğü |
|---|---|
| [BILGEM-AI/ARC-Challenge-TR](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR) | Bilim soruları |
| [BILGEM-AI/Hellaswag-TR](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR) | Sağduyu, cümle tamamlama |
| [BILGEM-AI/PIQA-TR](https://huggingface.co/datasets/BILGEM-AI/PIQA-TR) | Fiziksel sağduyu |
| [BILGEM-AI/GSM8K-TR](https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR) | Matematik |

Ana ölçüt her zaman **bayt başına bit (BPB)**: ayrılmış bir Türkçe doğrulama kümesi üzerinde.
Değerlendirme setlerinin lisansları ayrıca kontrol edilmeli.
