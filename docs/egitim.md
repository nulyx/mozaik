# Eğitim

Mozaik-300M'nin donanımı, eğitim ayarları ve aşamaları.

## Donanım: 15 × T4

| | Tek T4 | 15 T4 |
|---|---:|---:|
| Bellek | 16 GB | 240 GB (toplam) |
| fp16 teorik | 65 TFLOPS | ~975 TFLOPS |
| Gerçekçi verim | ~20 TFLOPS | ~300 TFLOPS |

- **Paralellik: veri paralelliği (DDP).** Mozaik-300M tek bir T4'e sığar
  (~295M × 16 bayt ≈ 4,7 GB + aktivasyon). Her GPU modelin tam kopyasını taşır, yalnızca
  gradyanlar paylaşılır. Model bölme (FSDP) gerekmez.
- **GPU'lar aynı kümede olmalı.** DDP, her adımda ~600 MB'lık gradyan alışverişi yapar. GPU'lar
  ayrı Colab/Kaggle hesaplarındaysa birlikte eğitim yapılamaz; ancak ayrı ayrı deneyler koşturulabilir.
- **Başlatma:** `torchrun --nnodes=<makine> --nproc_per_node=<gpu/makine> scripts/egit.py ...`
- **Bellek notu:** Bayt düzeyindeki katmanlar 16.384 pozisyonda çalıştığı için aktivasyon belleği
  hece tasarımından fazladır; gerekirse bayt düzeyinde aktivasyon yeniden hesaplama
  (gradient checkpointing) açılır.

### T4'e özel ayarlar

| Konu | Ayar | Neden |
|---|---|---|
| Hassasiyet | fp16 + `torch.amp.GradScaler` | T4 (Turing) bf16 desteklemiyor |
| Attention | `F.scaled_dot_product_attention` | FlashAttention 2 Turing'de çalışmıyor; PyTorch bellek dostu çekirdeğe geçer |
| Normalizasyon | RMSNorm fp32'de hesaplanır | fp16 taşmasını önler |
| Logit | Kayıp fp32'de hesaplanır | Sayısal kararlılık |
| Derleme | `torch.compile` | Küçük katmanları birleştirir |

## Eğitim ayarları (Mozaik-300M)

| Ayar | Değer |
|---|---|
| Dizi uzunluğu | 16.384 bayt (1.024 blok) |
| Mikro batch / GPU | 2 dizi (32.768 bayt) |
| Gradyan biriktirme | 2 adım |
| Global batch | 15 × 2 × 2 × 16.384 ≈ **~1M bayt** |
| Toplam | ~13,5 milyar bayt (%70 TR, %30 EN) |
| Adım sayısı | ~13,7 bin |
| Optimizer | AdamW (β₁ 0,9, β₂ 0,95, ε 1e-8), ağırlık azaltma 0,1 |
| Öğrenme oranı | Tepe 6e-4 |
| Program | WSD: 500 adım ısınma → sabit → son %10'da doğrusal azalma |
| Gradyan kırpma | 1,0 |
| Checkpoint | 30 dakikada bir + her aşama sonunda |

Mikro batch, bellek ölçümüne göre ayarlanır; global batch ~1M baytta sabit tutulur
(~2,3 Türkçe kelime/blok ile kabaca ~150 bin kelime).

### Süre

| Aşama | Veri | Süre (15 T4) |
|---|---:|---:|
| Pilot (Mozaik-20M) | ~250 MB | dakikalar |
| Ön eğitim (Mozaik-300M) | ~13,5 milyar bayt | **~3–4 saat** |
| SFT | ~50 bin konuşma × 2–3 tur | < 30 dakika |

## Aşamalar

1. **Pilot (Mozaik-20M):** Kod, veri hattı ve nedensellik doğrulanır. Sıkıştırma oranı
   (8× / 16× / 32×) ve karşılaştırma modelleri (hece, BPE) denenir.
   Bkz. [mimari.md](mimari.md#karşılaştırma-modelleri-pilot).
2. **Ön eğitim:** Karışım ve tur ağırlıkları [veri.md](veri.md)'de. Her batch ~%70 Türkçe,
   ~%30 İngilizce. Son %10'da (soğuma) yüksek kaliteli kaynakların payı artırılır.
3. **SFT:** Öğrenme oranı 2e-5, 2–3 tur, yalnızca asistan mesajlarında kayıp.
4. **Değerlendirme:** Dil ve kaynak bazında BPB, Türkçe ve İngilizce testler, sohbet örnekleri.

## İzleme

- Her adımda: kayıp, gradyan normu, öğrenme oranı, saniyedeki bayt, GradScaler ölçeği.
- Her 1.000 adımda: kaynak ve dil bazında doğrulama BPB'si, iki dilde birkaç örnek üretim.
- Kayıp birden düşerse nedensellik sızıntısından şüphelenilir ve test çalıştırılır.
- İlerleme tqdm ile yalnızca ana süreçte gösterilir ([gelistirme.md](gelistirme.md#betikler-ve-ilerleme-göstergesi)).
