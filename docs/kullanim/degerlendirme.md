# Değerlendirme

Mozaik'in ne kadar iyi olduğunu ölçmek: dil modelleme kalitesi, testler ve sohbet örnekleri.
Kod: `src/mozaik/eval/` · Betikler: `scripts/pilot/evaluate.py`, `scripts/base/evaluate.py`,
`scripts/sft/evaluate.py`

## Ölçütler

| Ölçüt | Ne ölçer? | Ne zaman? |
|---|---|---|
| **BPB** (bayt başına bit) | Dil modelleme kalitesi; düşük = iyi | Base ve SFT, her checkpoint |
| Çoktan seçmeli testler | Bilgi ve akıl yürütme | Base (son) ve SFT |
| Sohbet örnekleri | Talimat izleme, dil, üslup | SFT |
| Hız ve bellek | Bayt/saniye, ilk bayta kadar süre, VRAM | Çıkarım |

### BPB

```
BPB = total_loss_nats / (ln(2) * num_bytes)
```

- Tokenizer'dan bağımsızdır; ileride Mozaik başka modellerle karşılaştırılmak istenirse adil bir ölçüt olur.
- [veri.md](../tasarim/veri.md)'de her kaynaktan ayrılan ~1 MB'lık doğrulama kümeleri üzerinde hesaplanır.
- Rapor: **dil bazında** (TR / EN) ve **kaynak bazında** (haber, forum, Vikipedi…).
- `<pad>` baytları sayılmaz.

### Multiple-choice benchmarks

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
  bazı testlerde bu seviyeye yakın kalabilir.

### Chat samples

- Sabit ~50 soruluk set: 25 TR, 25 EN. Günlük sohbet, bilgi, yazma, çeviri, "bilmiyorum" demesi
  gereken sorular ve kullanıcının dilinde cevap verme.
- Cevaplar `<rapor>_chat.jsonl` (ör. `reports/sft_chat.jsonl`) dosyasına yazılır, elle incelenir.
- İki checkpoint'in cevapları yan yana karşılaştırılabilir.

## Çalıştırma

```bash
python scripts/pilot/evaluate.py      # BPB, benchmarks, sample texts, speed → reports/pilot.md
python scripts/base/evaluate.py       # same for Mozaik-300M → reports/base.md
python scripts/sft/evaluate.py        # SFT BPB, benchmarks (chat template), 50-question chat set → reports/sft.md

# Model on Drive, only some benchmarks with at most 500 items each
python scripts/base/evaluate.py --checkpoint-dir /content/drive/MyDrive/mozaik/checkpoints/base \
    --tasks arc_tr,belebele_tr --limit 500
```

Her adım (BPB, her test, örnekler, hız) tqdm ile ilerleme ve kalan süreyi gösterir. Seçenekler:
[betikler.md](betikler.md#değerlendirme-pilotevaluatepy-baseevaluatepy-sftevaluatepy).

## Rapor

`reports/<model>.md` dosyasına yazılır ve model kartının temelini oluşturur:

| Bölüm | İçerik |
|---|---|
| BPB | Dil ve kaynak bazında tablo |
| Testler | Doğruluk, rastgele tahmin seviyesi |
| Pilot | Mozaik-20M'in BPB'si ve örnek çıktıları; 300M ile karşılaştırma |
| Sohbet | Seçilmiş iyi ve kötü örnekler |
| Hız | Bayt/saniye, ilk bayta kadar süre, VRAM (T4 ve CPU) |

## Kod

```
src/mozaik/eval/
├── bpb.py         # bayt başına bit: kaynak, dil ve toplam; SFT için yalnızca asistan baytları
├── tasks.py       # çoktan seçmeli testler: uyarlayıcılar, bayta göre normalize edilmiş log-olasılık
├── chat_eval.py   # 50 soruluk sabit sohbet seti (25 TR, 25 EN; kategori etiketli)
├── speed.py       # üretim hızı, ilk bayta kadar süre, önbellek ve GPU belleği
└── report.py      # Türkçe Markdown rapor
```

- Testler: `arc_tr`, `hellaswag_tr`, `piqa_tr`, `belebele_tr`, `belebele_en`.
- BILGEM setlerinin sütun adlarının özgün İngilizce setlerle (ARC, HellaSwag, PIQA) aynı olduğu
  varsayıldı; ilk kullanımda doğrulanmalı. Veri seti bölümü sırayla `test`, `validation`, `train` denenir.
- BPB'de yalnızca gerçek baytlar (id < 256) sayılır; `<eos>`, sohbet tokenleri ve dolgu hariç.

## Kurallar

- Değerlendirme setleri eğitim verisinden çıkarılır (bkz. [veri.md](../tasarim/veri.md#temizlik)).
- Tüm değerlendirmeler sabit tohumla, tekrarlanabilir şekilde yapılır.
- Sonuçlar ve kullanılan checkpoint `DEVLOG.md`'ye yazılır.
