# Veri Setleri

Seslem-300M, **çeşitli** Türkçe kaynaklardan derlenen ~19 GB metinle eğitilir. Tek bir dev web
derlemi yerine 17 farklı kaynaktan (ansiklopedi, haber, forum, eğitici belgeler, kültür, bilim,
masal, tarif, matematik…) seçilmiş parçalar alınır.

> Bağlantılar, lisanslar ve boyutlar 27 Aralık 2026'da veri seti sayfalarından kontrol edildi.
> Kullanmadan önce lisansı tekrar kontrol edin. Kullanılan her set `ATTRIBUTION.md`'ye
> lisansıyla birlikte yazılmalıdır.

## Özet

| | Ön eğitim | Sohbet (SFT) |
|---|---:|---:|
| Kaynak sayısı | 17 | 12 |
| Ham metin | ~19 GB | ~50 bin konuşma |
| Benzersiz hece | ~8,9 milyar | — |
| Eğitimde görülen (1–3 tur) | ~18 milyar | 2–3 tur |
| Tokenize çıktı (`uint16`) | ~18 GB | küçük |
| Pilot | ~250 MB, ~120 milyon hece | — |

## 1. Ön eğitim (base)

### Kaynaklar

| Alan | Veri seti | Alt küme | Alınacak | ~Boyut | ~Hece | Lisans |
|---|---|---|---|---:|---:|---|
| Genel web (kaliteli) | [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | `tur_Latn` | Rastgele ~1,7M belge | 7 GB | 3,3B | ODC-By 1.0 |
| Ansiklopedi | [BILGEM-AI/BILGE-Wiki-Tr-Plus](https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus) | — | Tamamı (618 bin madde) | ~1 GB³ | 470M | CC BY 4.0¹ |
| Eğitici belgeler | [HuggingFaceFW/finepdfs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | `tur_Latn` | ~2 GB'a kadar | 2 GB³ | 940M | ODC-By 1.0 |
| Haber | [turkish-nlp-suite/Havadis](https://huggingface.co/datasets/turkish-nlp-suite/Havadis) | — | Rastgele yarısı (~370 bin) | 1,5 GB | 700M | CC BY-SA 4.0 |
| Forum sohbetleri | [turkish-nlp-suite/ForumSohbetleri](https://huggingface.co/datasets/turkish-nlp-suite/ForumSohbetleri) | 11 forumdan dengeli | ~400 bin konu | 2 GB | 940M | CC BY-SA 4.0 |
| Kültür ve sanat | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `KulturHaritasi` | Tamamı (133 bin) | 485 MB | 190M | CC BY-SA 4.0 |
| Teknoloji | OzenliDerlem | `TeknoYazilar` | Tamamı (161 bin) | 373 MB | 150M | CC BY-SA 4.0 |
| Gezi yazıları | OzenliDerlem | `GeziNotlari` | Tamamı (33 bin) | 173 MB | 67M | CC BY-SA 4.0 |
| Popüler bilim | OzenliDerlem | `PopularBilim` | Tamamı (23 bin) | 97 MB | 35M | CC BY-SA 4.0 |
| Köşe yazıları | OzenliDerlem | `YazarinKaleminden` | Tamamı (75 bin) | ~60 MB | 26M | CC BY-SA 4.0 |
| Masallar | OzenliDerlem | `MasalMasal` | Tamamı (2,6 bin) | 9 MB | 3M | CC BY-SA 4.0 |
| Klasik metinler | [wikimedia/wikisource](https://huggingface.co/datasets/wikimedia/wikisource) | `20231201.tr` | Tamamı (7,2 bin metin) | ölçülecek | ölçülecek | CC BY-SA 3.0 / GFDL |
| Sentetik hikâye | [BILGEM-AI/BILGE-Synthetic-Stories](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Stories) | — | ~260 bin hikâye | 1,5 GB | 700M | Apache 2.0 |
| Sentetik matematik | [BILGEM-AI/BILGE-Synthetic-Math](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Math) | — | ~270 bin anlatım | 1 GB | 470M | Apache 2.0 |
| Yemek tarifleri | [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | `structured` | Tamamı (74,8 bin tarif) | ~60 MB | 28M | CC BY 4.0 |
| İngilizce eğitici | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT` | İlk ~1 GB | 1 GB | ~570M² | ODC-By 1.0 |
| İngilizce matematik | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `finemath-4plus` | İlk ~0,5 GB | 0,5 GB | ~280M² | ODC-By 1.0 |
| **Toplam** | | | | **~19 GB** | **~8,9B** | |

¹ Kartta CC BY 4.0 yazıyor, ama metin Vikipedi'den geldiği için asıl lisans CC BY-SA.
² İngilizce kelimeler Türkçe kurallarla hecelenip çoğu harf yedeğine düştüğü için token sayısı tahmindir; pilotta ölçülecek.
³ Sayfada Türkçe alt kümenin boyutu verilmiyor; tahmindir, veri hattı ölçecek. Kaynak daha küçük çıkarsa fark FineWeb2-HQ'dan tamamlanır.

- Hece tahmini: Türkçede kelime başına ~3,2 hece, 1 MB metin ≈ ~470 bin hece.
- Payların dağılımı: genel web %37, forum ve haber %18, eğitici ve ansiklopedik %16, sentetik %13,
  OzenliDerlem %5, İngilizce %10, diğer %1.
- OzenliDerlem'in diğer alt kümeleri (`ViralMedya`, `SusluTrendler`, `Perdearkasi-Yorumlar`,
  `Serzenisler`) kalite açısından gerekli görülmediği için alınmıyor.

### Tur (epoch) ağırlıkları

| Grup | Kaynaklar | ~Benzersiz | Tur | ~Görülen |
|---|---|---:|---:|---:|
| Yüksek kalite | Vikipedi, FinePDFs-Edu, popüler bilim, masallar, klasik metinler, sentetik matematik | 1,9B | 3 | 5,8B |
| Orta | FineWeb2-HQ, kültür, teknoloji, gezi, köşe yazıları, sentetik hikâye, tarifler, İngilizce | 5,3B | 2 | 10,6B |
| Ham dil | Haber, forum | 1,6B | 1 | 1,6B |
| **Toplam** | | **8,9B** | | **~18B** |

- **Soğuma (cooldown):** WSD programının son ~%10'luk azalma aşamasında yalnızca yüksek kaliteli
  grup ve FineWeb2-HQ kullanılır.
- Hiçbir kaynak 3 turdan fazla tekrarlanmaz.

### İndirme ve saklama

- Hiçbir veri seti tam indirilmez. Büyük setler **akışla** okunur, karıştırılır ve hedef boyuta
  ulaşınca durulur.
- Okunacak ham metin ~19 GB; sıkıştırılmış indirme ~8–10 GB.
- FineWeb2-HQ dosyalarında belge başına 768 boyutlu gömme vektörleri de var; yalnızca `text`
  sütunu okunmalı. Bu çalışmazsa dosyalar tek tek indirilip metni alındıktan sonra silinir.
- Ham metin saklanmaz; doğrudan tokenize edilip `uint16` parçalarına (her biri ~500M hece = 1 GB)
  yazılır. Her parça bir kaynağa aittir, böylece karışım oranları eğitimde ayarlanabilir.
- **Depolama:** Tokenize çıktı ~18 GB ve Google Drive'ın ücretsiz 15 GB'ını aşar. Eğitim
  makinelerinin diskinde ya da paylaşılan bir depolamada tutulmalıdır.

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
3. Kaynaklar arası tam ve yakın tekrarları MinHash ile ayıkla (Havadis ile FineWeb2-HQ çakışabilir).
4. Sentetik setlerde İngilizce artık cümleleri ve üretici ön sözlerini temizle.
5. Değerlendirme setleriyle çakışan belgeleri ele.
6. Her kaynaktan ~1 MB ayrılmış doğrulama kümesi bırak.

## 2. Sohbet eğitimi (SFT)

Hedef: **~50 bin konuşma**, farklı görev ve üsluplardan. Araç çağrısı (tool calling), kod ve
uzun akıl yürütme verisi elenir.

| Veri seti | Boyut | Alınacak | Lisans | Neden |
|---|---:|---:|---|---|
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 204 bin (tüm diller) | Türkçenin tamamı | Apache 2.0 | İnsan yazımı soru-cevap. `language_code == "tur"`. |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | 135 bin mesaj | `lang == "tr"` ağaçlarının tamamı | Apache 2.0 | Çok turlu, insan yazımı görünüyor. Mesaj ağaçlarından konuşma kurulur. |
| [SoAp9035/everyday-conversations-tur](https://huggingface.co/datasets/SoAp9035/everyday-conversations-tur) | 3.000 | Tamamı | Apache 2.0 | Günlük sohbet, 6–8 mesaj. |
| [emreseyhan/Turkish-customer-service-conversations](https://huggingface.co/datasets/emreseyhan/Turkish-customer-service-conversations) | 2.695 | Tamamı | CC BY 4.0 | Çağrı merkezi diyalogları, 2–17 mesaj. |
| [MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) | 99.847 | ~15 bin | Apache 2.0 (atıf ister) | Çok turlu, 18 kategori. Araç, kod ve `reasoning_content` atılır. |
| [cisimcik/turkish-chat-max-25k](https://huggingface.co/datasets/cisimcik/turkish-chat-max-25k) | 24.543 | ~8 bin | Apache 2.0 | Özetleme, çeviri, yaratıcı yazı, sohbet. Araç ve kod atılır. |
| [akoksal/muri-it](https://huggingface.co/datasets/akoksal/muri-it) | 18.010 Türkçe | ~8 bin | Apache 2.0 | İnsan yazımı metinden ters talimat. `language == "tur"`. |
| [Quardo/wikipedia-turkish-qa-v2](https://huggingface.co/datasets/Quardo/wikipedia-turkish-qa-v2) | 63.777 makale | ~5 bin soru-cevap | WTFPL | Vikipedi'den bilgi soruları (o3-mini ile üretilmiş, filtrelenmemiş; elden geçirilmeli). |
| [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | 74,8 bin | `instruction` alt kümesinden ~2 bin | CC BY 4.0 | Yemek tarifi isteği ve cevabı. |
| [nisancoskun/turkish_general_knowledge_qa](https://huggingface.co/datasets/nisancoskun/turkish_general_knowledge_qa) | 1.000 | Tamamı | MIT | Genel kültür: tarih, coğrafya, edebiyat, bilim. |
| [ritterlich/tr-alignment-dataset](https://huggingface.co/datasets/ritterlich/tr-alignment-dataset) | 9,93 bin | ~3 bin (`chosen`) | Apache 2.0 | Güvenlik; uydurma bilgi yerine "bilmiyorum" demek. |
| **Seslem kimlik seti** (kendimiz) | — | ~1–2 bin | Apache 2.0 | Modelin adı, kişiliği ve üslubu. |

### Elenenler

| Veri seti | Neden |
|---|---|
| Human-Convs/Bluesky-Turkish-Multi-Turn-Conversations | Lisans yok; gerçek kişilerin sosyal medya mesajları, anonimleştirme belirtilmemiş. |
| kategosari/KI_turkish_conversation | Lisans ve kaynak belirtilmemiş. |
| sixfingerdev/turkish-qa-multi-dialog-dataset | Lisans geri çekilmiş; alt kaynakların lisansı doğrulanamamış. |
| barandinho/turkish-short-stories | Lisans yok; bir siteden kazınmış, yalnızca 28 hikâye. |
| Uunan/turkish-cuisine-qa | CC BY-NC 4.0: ticari olmayan kullanım şartı Apache 2.0 hedefimizle uyumsuz. |
| furkanunluturk/turkce-atasozleri | GPL-3.0: paylaşım şartı Apache 2.0 hedefimizle uyumsuz. |
| mertbozkurt/turkish-recipe | Bir siteden kazınmış; yerine CC BY 4.0 lisanslı Ethosoft seti seçildi. |
| moganai/lavoir-dialogues-tr | Sohbet değil, sınıflandırma verisi. |

### SFT hazırlama kuralları

- Sohbet şablonu ve blok hizalaması: [tokenizer.md](tokenizer.md#sohbet-şablonu).
- Kayıp yalnızca asistan mesajlarında hesaplanır.
- 8.192 heceyi aşan konuşmalar kesilmez, elenir.
- Sistem mesajları ve akıl yürütme alanları atılır; yerine kısa, sabit bir Seslem sistem mesajı konur.
- Sentetik setlerde İngilizce artıklar ve yarım cevaplar elenir.

## 3. Değerlendirme (eğitimde kullanılmaz)

| Veri seti | Ölçtüğü |
|---|---|
| [BILGEM-AI/ARC-Challenge-TR](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR) | Bilim soruları |
| [BILGEM-AI/Hellaswag-TR](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR) | Sağduyu, cümle tamamlama |
| [BILGEM-AI/PIQA-TR](https://huggingface.co/datasets/BILGEM-AI/PIQA-TR) | Fiziksel sağduyu |
| [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) (`tur_Latn`) | Okuduğunu anlama |

Ana ölçüt **bayt başına bit (BPB)**: her kaynağın ayrılmış doğrulama kümesi üzerinde, kaynak
kaynak raporlanır.

## Lisans notu

- **CC BY-SA** kaynaklar (OzenliDerlem, Havadis, ForumSohbetleri, Vikipedi, Wikisource) atıf ve
  "aynı lisansla paylaş" şartı taşır. Bu verilerle eğitilmiş model ağırlıklarının bu şarta
  tabi olup olmadığı hukuken net değil; yaygın uygulama atıf vermektir.
- **ODC-By** kaynaklar Common Crawl kullanım şartlarına da tabidir.
- Hukuki danışmanlık değildir; ticari kullanımda bir uzmana danışılmalı.
