# Eğitim

Seslem-300M'nin donanımı, eğitim ayarları ve aşamaları.

## Donanım: 15 × T4

| | Tek T4 | 15 T4 |
|---|---:|---:|
| Bellek | 16 GB | 240 GB (toplam) |
| fp16 teorik | 65 TFLOPS | ~975 TFLOPS |
| Gerçekçi verim | ~20 TFLOPS | ~300 TFLOPS |

- **Paralellik: veri paralelliği (DDP).** Seslem-300M tek bir T4'e sığar
  (~294M × 16 bayt ≈ 4,7 GB + aktivasyon). Her GPU modelin tam kopyasını taşır, yalnızca
  gradyanlar paylaşılır. Model bölme (FSDP) gerekmez.
- **GPU'lar aynı kümede olmalı.** DDP, her adımda ~600 MB'lık gradyan alışverişi yapar. GPU'lar
  ayrı Colab/Kaggle hesaplarındaysa birlikte eğitim yapılamaz; ancak ayrı ayrı deneyler koşturulabilir.
- **Başlatma:** `torchrun --nnodes=<makine> --nproc_per_node=<gpu/makine> -m seslem.train ...`

### T4'e özel ayarlar

| Konu | Ayar | Neden |
|---|---|---|
| Hassasiyet | fp16 + `torch.amp.GradScaler` | T4 (Turing) bf16 desteklemiyor |
| Attention | `F.scaled_dot_product_attention` | FlashAttention 2 Turing'de çalışmıyor; PyTorch bellek dostu çekirdeğe geçer |
| Normalizasyon | RMSNorm fp32'de hesaplanır | fp16 taşmasını önler |
| Logit | Kayıp fp32'de hesaplanır | Sayısal kararlılık |
| Derleme | `torch.compile` | Küçük katmanları birleştirir |

## Eğitim ayarları (Seslem-300M)

| Ayar | Değer |
|---|---|
| Dizi uzunluğu | 8.192 hece (1.024 blok) |
| Mikro batch / GPU | 2 dizi (16.384 hece) |
| Gradyan biriktirme | 2 adım |
| Global batch | 15 × 2 × 2 × 8.192 ≈ **0,5M hece** |
| Toplam hece | ~18 milyar |
| Adım sayısı | ~36 bin |
| Optimizer | AdamW (β₁ 0,9, β₂ 0,95, ε 1e-8), ağırlık azaltma 0,1 |
| Öğrenme oranı | Tepe 6e-4 |
| Program | WSD: 1.000 adım ısınma → sabit → son %10'da doğrusal azalma |
| Gradyan kırpma | 1,0 |
| Checkpoint | 30 dakikada bir + her aşama sonunda |

Mikro batch, bellek ölçümüne göre ayarlanır; global batch ~0,5M hecede sabit tutulur.

### Süre

| Aşama | Hece | Süre (15 T4) |
|---|---:|---:|
| Pilot (Seslem-20M) | ~120M | dakikalar |
| Ön eğitim (Seslem-300M) | ~18B | **~6–9 saat** |
| SFT | ~50 bin konuşma × 2–3 tur | < 30 dakika |

## Aşamalar

1. **Pilot (Seslem-20M):** Kod, veri hattı ve nedensellik doğrulanır. Sözlük boyutu
   (2.048 / 4.096), sıkıştırma (4× / 8×) ve boşluk modu (önek / ayrı) karşılaştırılır.
   Karşılaştırma modelleri: [mimari.md](mimari.md#karşılaştırma-modelleri-pilot).
2. **Ön eğitim:** Karışım ve tur ağırlıkları [veri.md](veri.md)'de. Son %10'da (soğuma)
   yalnızca yüksek kaliteli veri.
3. **SFT:** Öğrenme oranı 2e-5, 2–3 tur, yalnızca asistan mesajlarında kayıp.
4. **Değerlendirme:** Kaynak bazında BPB, Türkçe testler, sohbet örnekleri.

## İzleme

- Her adımda: kayıp, gradyan normu, öğrenme oranı, saniyedeki hece, GradScaler ölçeği.
- Her 1.000 adımda: kaynak bazında doğrulama BPB'si ve birkaç örnek üretim.
- Kayıp birden düşerse nedensellik sızıntısından şüphelenilir ve test çalıştırılır.
