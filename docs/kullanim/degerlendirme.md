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

### Blok içi konum tanısı

Blok sınırlarının ne kadara mal olduğunu ölçer (`src/mozaik/eval/blocks.py`). Pilot ve base
değerlendirmesinde BPB ile aynı geçişte hesaplanır; ek ileri geçiş gerekmez. Tanı modelin blok
moduna göre çalışır.

Ortak tanımlar:

- Global model blok başına bir kez çalışır. Bloğun p. baytı, bloğun başından beri gelen p baytı
  yalnızca küçük yerel decoder'dan görür.
- Kelime başı: boşluk, sekme ya da satır sonundan sonraki ilk bayt (çok baytlı UTF-8 harflerde ilk
  bayt). Aradaki dolgular atlanır: kelime sınırlı blok başında açılan kelime de kelime başıdır.
- Rapor: dil bazında, her konum için "tümü" ve "kelime başı" BPB'si, kelime başlarının payı, blok
  başına dolu konum sayısı. Her belgenin ilk bloğu sayılmaz (ilk kelime orada hep 1. konumdadır).

**Kelime sınırlı bloklarda (varsayılan):** Konumlar 0–23'tür. Tanı, kuralın gerçekte ne yaptığını
gösterir:

- Kelime başlarının ne kadarının blok başında (0. konumda) olduğu. Bir blok 2–3 kelime taşıdığı için
  bu pay ~%30 civarındadır (sabit bloklarda ~%6).
- Blok başına ortalama dolu konum (gerçek metinde ~20 / 24).
- Kelime başı BPB'sinin konuma göre değişimi: 0. konumdaki kelime başları ucuzsa ve diğer konumlar
  sabit bloklu pilottakinden kötü değilse kural işe yarıyordur.
- Değerlendirme betiği özeti ekrana yazar: `blok tanısı (kelime sınırlı bloklar: ...): EN 31% blok
  başında, 20.1 dolu konum · TR ... · toplam ...`.

**Sabit bloklarda (`block_mode = "fixed"`):** Konumlar 0–15'tir ve tanı kelime sınırlı blokların
kazancını önceden tahmin eder:

- Kelimenin bloğun neresinde başladığı rastgeledir. Bu yüzden kelime başı baytlarının konuma göre
  BPB'si doğal bir deneydir: 0. konumdaki ile 15. konumdaki arasındaki fark, sabit sınırların
  maliyetidir.
- **Kelime sınırlı blokların tahmini kazancı:** Tanı, kelime sınırlı blok kuralını değerlendirme
  metninin üzerinde çalıştırır (24 baytlık yuva, en az 16 bayt dolduktan sonraki ilk boşlukta
  kapanır). Her kelime başı bu kuralda düşeceği konuma taşınır ve o konumun ölçülen kelime başı
  BPB'siyle fiyatlanır. Toplam bitteki azalma tahmini kazançtır.
  - Kural kelime başlarının ~%30'unu blok başına taşır (sabit bloklarda ~%6). Rapor bu iki oranı da
    yazar.
  - Kuralda bazı kelimeler 16. bayttan sonra başlar; sabit bloklarda böyle konum olmadığı için
    onlara 15. konumun değeri verilir. Bu, tahmini biraz iyimser bırakır.
- **Üst sınır:** Bütün kelime başları blok başındaki kadar kolay tahmin edilseydi toplam bitin
  azalacağı oran; yani sabit sınırların kelime başlarına toplam maliyeti. Hiçbir blok tasarımı
  buna ulaşamaz. Repo metinlerinde, kelime başı maliyeti konumla doğrusal artan yapay bir profille
  tahmini kazanç üst sınırın ~0,2 katı çıktı.
- Tahminler yalnızca kelime başı baytlarını sayar; blok sayısının değişmesini, dolgunun hesap
  maliyetini ve kelimenin geri kalan baytlarını hesaba katmaz. Yön gösterir, kesin değildir.
- Değerlendirme betiği özeti ekrana yazar:
  `blok tanısı (...): EN 0.9% (4.1%) · TR ... · toplam ...` (tahmini kazanç, parantezde üst sınır).

Blok sınırı nedensel olmalıdır: sınır kararı yalnızca görülmüş baytlara dayanır (bir boşluk
üretildikten sonra blok kapanır). "Önümüzdeki birimde kelime başlıyorsa bloğu orada aç" gibi bir
kural geleceği kullanır; eğitimde sızıntı olur, üretimde uygulanamaz.

BPB iki modda da yalnızca gerçek baytları sayar (`<pad>` sayılmaz); bu yüzden kelime sınırlı ve
sabit bloklu modellerin BPB'leri doğrudan karşılaştırılabilir.

Kelime sınırlı bloklar varsayılandır ([PLAN.md](../../PLAN.md), "Kelime sınırlı bloklar"). Asıl
karar pilotta eşit hesapla yapılan karşılaştırmadır (`configs/pilot.toml` ve
`configs/pilot-fixed.toml`); tanı iki pilotta da sonucu yorumlamaya yardım eder (eşikler kaba):

| Pilot karşılaştırması ve tanı | Karar |
|---|---|
| `word`, `fixed`ten iyi ya da ona eşit | `word` varsayılan kalır (150M'de hesap farkı ~%2 ile önemsiz; kelimeler blok başında açılır) |
| `fixed` açıkça iyi | Varsayılan `fixed`e döner |
| Üst sınır ~%3'ten fazla, tahmini kazanç küçük | Ek olarak encoder'a n-gram hash gömmeleri denenir (her kelime başına yardım eder, yalnızca blok başındakine değil) |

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
- Rastgele tahmin seviyesi raporla birlikte verilir (ör. 4 seçenekte %25). 150M bir model
  bazı testlerde bu seviyeye yakın kalabilir.

### Chat samples

- Sabit ~50 soruluk set: 25 TR, 25 EN. Günlük sohbet, bilgi, yazma, çeviri, "bilmiyorum" demesi
  gereken sorular ve kullanıcının dilinde cevap verme.
- Cevaplar `<rapor>_chat.jsonl` (ör. `reports/sft_chat.jsonl`) dosyasına yazılır, elle incelenir.
- İki checkpoint'in cevapları yan yana karşılaştırılabilir.

## Çalıştırma

```bash
python scripts/pilot/evaluate.py      # BPB, benchmarks, sample texts, speed → reports/pilot.md
python scripts/base/evaluate.py       # same for Mozaik-150M → reports/base.md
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
| Blok içi konum | Konuma göre BPB (tümü ve kelime başı); kelime sınırlı bloklarda blok başı payı ve doluluk, sabit bloklarda kaba kazanç tahmini (pilot ve base) |
| Testler | Doğruluk, rastgele tahmin seviyesi |
| Pilot | Mozaik-20M'in BPB'si ve örnek çıktıları; 150M ile karşılaştırma |
| Sohbet | Seçilmiş iyi ve kötü örnekler |
| Hız | Bayt/saniye, ilk bayta kadar süre, VRAM (T4 ve CPU) |

## Kod

```
src/mozaik/eval/
├── bpb.py         # bayt başına bit: kaynak, dil ve toplam; SFT için yalnızca asistan baytları
├── blocks.py      # blok içi konuma göre BPB: kelime sınırlı ve sabit blokların tanısı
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
