# Veri Setleri

Seslem **az ama çeşitli** veriyle eğitilir. Her kaynaktan küçük, seçilmiş bir parça alınır;
hedef, tek bir dev web derlemi yerine çok sayıda farklı alandan (ansiklopedi, haber, forum,
masal, bilim, yemek, matematik…) temiz Türkçe metin.

> Bağlantılar, lisanslar ve boyutlar 27 Aralık 2026'da veri seti sayfalarından kontrol edildi.
> Kullanmadan önce lisansı tekrar kontrol edin. Kullanılan her set `ATTRIBUTION.md`'ye
> lisansıyla birlikte yazılmalıdır.

## Özet

| | Ön eğitim | Sohbet (SFT) |
|---|---:|---:|
| Kaynak sayısı | 17 | 12 |
| Ham metin | ~2,6 GB | ~40 bin konuşma |
| Benzersiz hece | ~1,2 milyar | — |
| Eğitimde görülen (2–4 tur) | ~3,5 milyar | 2–3 tur |
| Tokenize çıktı (`uint16`) | ~2,4 GB | küçük |

## 1. Ön eğitim (base)

### Kaynaklar

| Alan | Veri seti | Alt küme | Alınacak | ~Boyut | ~Hece | Lisans |
|---|---|---|---|---:|---:|---|
| Genel web (kaliteli) | [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | `tur_Latn` | Rastgele ~150 bin belge | 600 MB | 280M | ODC-By 1.0 |
| Ansiklopedi | [BILGEM-AI/BILGE-Wiki-Tr-Plus](https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus) | — | `quality_score`'u en yüksek ~100 bin madde | 300 MB | 140M | CC BY 4.0¹ |
| Eğitici belgeler | [HuggingFaceFW/finepdfs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | `tur_Latn` | ~20 bin belge | 200 MB | 95M | ODC-By 1.0 |
| Haber | [turkish-nlp-suite/Havadis](https://huggingface.co/datasets/turkish-nlp-suite/Havadis) | — | Rastgele ~50 bin haber | 200 MB | 95M | CC BY-SA 4.0 |
| Forum sohbetleri | [turkish-nlp-suite/ForumSohbetleri](https://huggingface.co/datasets/turkish-nlp-suite/ForumSohbetleri) | birkaç forum | ~30 bin konu | 150 MB | 70M | CC BY-SA 4.0 |
| Kültür ve sanat | [turkish-nlp-suite/OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem) | `KulturHaritasi` | ~40 bin yazı | 150 MB | 70M | CC BY-SA 4.0 |
| Gezi yazıları | OzenliDerlem | `GeziNotlari` | Tamamı (33 bin) | 173 MB | 67M | CC BY-SA 4.0 |
| Popüler bilim | OzenliDerlem | `PopularBilim` | Tamamı (23 bin) | 97 MB | 35M | CC BY-SA 4.0 |
| Teknoloji | OzenliDerlem | `TeknoYazilar` | ~40 bin yazı | 100 MB | 47M | CC BY-SA 4.0 |
| Köşe yazıları | OzenliDerlem | `YazarinKaleminden` | Tamamı (75 bin) | ~60 MB | 26M | CC BY-SA 4.0 |
| Masallar | OzenliDerlem | `MasalMasal` | Tamamı (2,6 bin) | 9 MB | 3M | CC BY-SA 4.0 |
| Klasik metinler | [wikimedia/wikisource](https://huggingface.co/datasets/wikimedia/wikisource) | `20231201.tr` | Tamamı (7,2 bin metin) | ölçülecek | ölçülecek | CC BY-SA 3.0 / GFDL |
| Sentetik hikâye | [BILGEM-AI/BILGE-Synthetic-Stories](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Stories) | — | ~25 bin hikâye | 150 MB | 70M | Apache 2.0 |
| Sentetik matematik | [BILGEM-AI/BILGE-Synthetic-Math](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Math) | — | ~25 bin anlatım | 100 MB | 47M | Apache 2.0 |
| Yemek tarifleri | [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | `structured` | Tamamı (74,8 bin tarif) | ~60 MB | 28M | CC BY 4.0 |
| İngilizce eğitici | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT` | İlk ~100 MB | 100 MB | ~55M² | ODC-By 1.0 |
| İngilizce matematik | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `finemath-4plus` | İlk ~50 MB | 50 MB | ~30M² | ODC-By 1.0 |
| **Toplam** | | | | **~2,6 GB** | **~1,2B** | |

¹ Kartta CC BY 4.0 yazıyor, ama metin Vikipedi'den geldiği için asıl lisans CC BY-SA.
² İngilizce kelimeler Türkçe kurallarla hecelenip çoğu harf yedeğine düştüğü için token sayısı tahmindir; pilotta ölçülecek.

- Hece tahmini: Türkçede kelime başına ~3,2 hece, 1 MB metin ≈ ~470 bin hece.
- OzenliDerlem'in diğer alt kümeleri (`ViralMedya`, `SusluTrendler`, `Perdearkasi-Yorumlar`,
  `Serzenisler`) kalite ve çeşitlilik açısından gerekli görülmediği için alınmıyor.

### Tur (epoch) ağırlıkları

Veri az olduğu için aynı metin birkaç kez görülür. Kaliteli kaynaklar daha çok tekrarlanır:

| Grup | Kaynaklar | Tur |
|---|---|---:|
| Yüksek kalite | Vikipedi, FinePDFs-Edu, popüler bilim, masallar, klasik metinler, matematik | 4 |
| Orta | FineWeb2-HQ, kültür, gezi, teknoloji, köşe yazıları, hikâyeler, tarifler, İngilizce | 3 |
| Ham dil | Haber, forum | 2 |

Toplam: ~1,2 milyar benzersiz heceden **~3,5 milyar hece** eğitim. 4 turun üstüne çıkılmaz;
ötesinde model ezberlemeye başlar.

### İndirme

- Hiçbir veri seti tam indirilmez. Büyük setler (FineWeb2-HQ, Havadis, ForumSohbetleri,
  FinePDFs-Edu, BILGE) **akışla** okunur, hedef boyuta ulaşınca durulur.
- Toplam okunacak ham metin ~2,6 GB; sıkıştırılmış indirme ~1,2–1,5 GB.
- FineWeb2-HQ dosyalarında belge başına 768 boyutlu gömme vektörleri de var; yalnızca `text`
  sütunu okunmalı.
- Ham metin saklanmaz; doğrudan tokenize edilip `uint16` parçalarına yazılır (~2,4 GB).
  Google Drive'ın ücretsiz 15 GB alanına rahatça sığar.
- Pilot için aynı karışımdan ~250 MB (≈ 120M hece) yeterli.

```python
from datasets import load_dataset

ds = load_dataset("epfml/FineWeb2-HQ", "tur_Latn", split="train", streaming=True, columns=["text"])
ds = ds.shuffle(seed=42, buffer_size=10_000)
for ornek in ds:
    ...  # temizle, tokenize et, parçaya yaz; hedef boyuta ulaşınca dur
```

## 2. Sohbet eğitimi (SFT)

Hedef: **~40 bin konuşma**, farklı görev ve üsluplardan. Araç çağrısı (tool calling), kod ve
uzun akıl yürütme verisi elenir; bu boyuttaki bir model bunları öğrenemez.

| Veri seti | Boyut | Alınacak | Lisans | Neden |
|---|---:|---:|---|---|
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 204 bin (tüm diller) | Türkçenin tamamı | Apache 2.0 | İnsan yazımı soru-cevap. `language_code == "tur"`. |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | 135 bin mesaj | `lang == "tr"` ağaçlarının tamamı | Apache 2.0 | Çok turlu, insan yazımı görünüyor. Mesaj ağaçlarından konuşma kurulur. |
| [SoAp9035/everyday-conversations-tur](https://huggingface.co/datasets/SoAp9035/everyday-conversations-tur) | 3.000 | Tamamı | Apache 2.0 | Günlük sohbet, 6–8 mesaj. |
| [emreseyhan/Turkish-customer-service-conversations](https://huggingface.co/datasets/emreseyhan/Turkish-customer-service-conversations) | 2.695 | Tamamı | CC BY 4.0 | Çağrı merkezi diyalogları, 2–17 mesaj. |
| [MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) | 99.847 | ~10 bin | Apache 2.0 (atıf ister) | Çok turlu, 18 kategori. Araç, kod ve `reasoning_content` atılır. |
| [cisimcik/turkish-chat-max-25k](https://huggingface.co/datasets/cisimcik/turkish-chat-max-25k) | 24.543 | ~5 bin | Apache 2.0 | Özetleme, çeviri, yaratıcı yazı, sohbet. Araç ve kod atılır. |
| [akoksal/muri-it](https://huggingface.co/datasets/akoksal/muri-it) | 18.010 Türkçe | ~5 bin | Apache 2.0 | İnsan yazımı metinden ters talimat. `language == "tur"`. |
| [Quardo/wikipedia-turkish-qa-v2](https://huggingface.co/datasets/Quardo/wikipedia-turkish-qa-v2) | 63.777 makale | ~3 bin soru-cevap | WTFPL | Vikipedi'den bilgi soruları (o3-mini ile üretilmiş, filtrelenmemiş; elden geçirilmeli). |
| [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | 74,8 bin | `instruction` alt kümesinden ~2 bin | CC BY 4.0 | Yemek tarifi isteği ve cevabı. |
| [nisancoskun/turkish_general_knowledge_qa](https://huggingface.co/datasets/nisancoskun/turkish_general_knowledge_qa) | 1.000 | Tamamı | MIT | Genel kültür: tarih, coğrafya, edebiyat, bilim. |
| [ritterlich/tr-alignment-dataset](https://huggingface.co/datasets/ritterlich/tr-alignment-dataset) | 9,93 bin | ~2 bin (`chosen`) | Apache 2.0 | Güvenlik; uydurma bilgi yerine "bilmiyorum" demek. |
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

Ana ölçüt **bayt başına bit (BPB)**: her kaynaktan ayrılmış küçük bir Türkçe doğrulama
kümesi üzerinde, kaynak kaynak raporlanır.

## Lisans notu

- **CC BY-SA** kaynaklar (OzenliDerlem, Havadis, ForumSohbetleri, Vikipedi, Wikisource) atıf ve
  "aynı lisansla paylaş" şartı taşır. Bu verilerle eğitilmiş model ağırlıklarının bu şarta
  tabi olup olmadığı hukuken net değil; yaygın uygulama atıf vermektir.
- **ODC-By** kaynaklar Common Crawl kullanım şartlarına da tabidir.
- Hukuki danışmanlık değildir; ticari kullanımda bir uzmana danışılmalı.
