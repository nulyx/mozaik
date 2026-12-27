# Değerlendirme

Mozaik'in ne kadar iyi olduğunu ölçmek: dil modelleme kalitesi, testler ve sohbet örnekleri.
Kod: `src/mozaik/eval/` · Betik: `scripts/degerlendir.py`

## Ölçütler

| Ölçüt | Ne ölçer? | Ne zaman? |
|---|---|---|
| **BPB** (bayt başına bit) | Dil modelleme kalitesi; düşük = iyi | Base ve SFT, her checkpoint |
| Çoktan seçmeli testler | Bilgi ve akıl yürütme | Base (son) ve SFT |
| Sohbet örnekleri | Talimat izleme, dil, üslup | SFT |
| Hız ve bellek | Bayt/saniye, ilk bayta kadar süre, VRAM | Çıkarım |

### BPB

```
BPB = toplam kayıp (nat) / (ln 2 × bayt sayısı)
```

- Tokenizer'dan bağımsızdır; Mozaik, hece ve BPE modellerini **adil** karşılaştırmayı sağlar.
  BPE modeli için kayıp, token'ların kapsadığı bayt sayısına bölünür.
- [veri.md](veri.md)'de her kaynaktan ayrılan ~1 MB'lık doğrulama kümeleri üzerinde hesaplanır.
- Rapor: **dil bazında** (TR / EN) ve **kaynak bazında** (haber, forum, Vikipedi…).
- `<pad>` baytları sayılmaz.

### Çoktan seçmeli testler

| Test | Dil | Ölçtüğü |
|---|---|---|
| [BILGEM-AI/ARC-Challenge-TR](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR) | TR | Bilim soruları |
| [BILGEM-AI/Hellaswag-TR](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR) | TR | Sağduyu |
| [BILGEM-AI/PIQA-TR](https://huggingface.co/datasets/BILGEM-AI/PIQA-TR) | TR | Fiziksel sağduyu |
| [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) | TR, EN | Okuduğunu anlama |

- **Yöntem (base):** Her seçenek için soru + seçenek metninin log-olasılığı hesaplanır,
  **bayt sayısına bölünür** (uzun seçenekler cezalandırılmasın diye) ve en yüksek olan seçilir.
- **Yöntem (SFT):** Aynı log-olasılık yöntemi, sohbet şablonuyla.
- 0-shot; isteğe bağlı 5-shot.
- Rastgele tahmin seviyesi raporla birlikte verilir (ör. 4 seçenekte %25). 300M bir model
  bazı testlerde bu seviyeye yakın kalabilir; asıl karşılaştırma pilot modellerle yapılır.

### Sohbet örnekleri

- Sabit ~50 soruluk set: 25 TR, 25 EN. Günlük sohbet, bilgi, yazma, çeviri, "bilmiyorum" demesi
  gereken sorular ve kullanıcının dilinde cevap verme.
- Cevaplar `degerlendirme/sohbet/<checkpoint>.jsonl` dosyasına yazılır, elle incelenir.
- İki checkpoint'in cevapları yan yana karşılaştırılabilir.

## Çalıştırma

```bash
# Doğrulama BPB'si (dil ve kaynak bazında)
python scripts/degerlendir.py bpb --checkpoint checkpoints/base/mozaik-300m-base.pt --veri veri/dogrulama/

# Çoktan seçmeli testler
python scripts/degerlendir.py testler --checkpoint ... --testler arc_tr,hellaswag_tr,piqa_tr,belebele

# Sohbet örnekleri
python scripts/degerlendir.py sohbet --checkpoint checkpoints/sft/mozaik-300m-sohbet.pt

# Hepsi, tek rapor
python scripts/degerlendir.py hepsi --checkpoint ... --rapor raporlar/mozaik-300m.md
```

Her komut tqdm ile ilerleme ve kalan süreyi gösterir.

## Rapor

`raporlar/<model>.md` dosyasına yazılır ve model kartının temelini oluşturur:

| Bölüm | İçerik |
|---|---|
| BPB | Dil ve kaynak bazında tablo |
| Testler | Doğruluk, rastgele seviye, karşılaştırma modelleri |
| Pilot karşılaştırması | Mozaik (8× / 16× / 32×), hece, BPE: aynı veri ve bütçe |
| Sohbet | Seçilmiş iyi ve kötü örnekler |
| Hız | Bayt/saniye, ilk bayta kadar süre, VRAM (T4 ve CPU) |

## Kurallar

- Değerlendirme setleri eğitim verisinden çıkarılır (bkz. [veri.md](veri.md#temizlik)).
- Tüm değerlendirmeler sabit tohumla, tekrarlanabilir şekilde yapılır.
- Sonuçlar ve kullanılan checkpoint `DEVLOG.md`'ye yazılır.
