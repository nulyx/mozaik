# Eğitim

Mozaik-150M'nin donanımı, ön eğitim (base) ve sohbet eğitimi (instruct / SFT).

## Donanım

| Model | Donanım |
|---|---|
| Pilot (Mozaik-20M) | **1 × L4** (24 GB, bf16) |
| Base ve SFT (Mozaik-150M) | Henüz belli değil |

- **Paralellik: veri paralelliği (DDP).** Birden fazla GPU'da `torchrun` ile çalışır. Mozaik-150M
  16 GB'lık bir GPU'ya rahatça sığar (~154M ağırlık + Muon/AdamW optimizer durumu + aktivasyon; Muon tek
  momentum tuttuğu için optimizer belleği saf AdamW'ye göre ~%35–40 daha düşüktür). Her GPU modelin
  tam kopyasını taşır, yalnızca gradyanlar paylaşılır. Model bölme (FSDP) gerekmez.
- **GPU'lar aynı kümede olmalı.** DDP, her adımda ~300 MB'lık gradyan alışverişi yapar. GPU'lar
  ayrı Colab/Kaggle hesaplarındaysa birlikte eğitim yapılamaz; ancak ayrı ayrı deneyler koşturulabilir.
- **Bellek notu:** Dizi başına aktivasyon kelime sınırlı bloklarda (24.576 konum) en çok ~4,5 GB,
  sabit bloklarda (16.384 bayt) en çok ~3 GB (300M için yapılan tahmin; 150M'de global transformer
  küçüldüğü için daha az, yerel katmanlar aynı kaldığı için fark sınırlı). Gerekirse yalnızca bayt düzeyindeki katmanlarda aktivasyon yeniden
  hesaplama (gradient checkpointing) açılır.

### Eski GPU'lar (ör. T4) için ayarlar

| Konu | Ayar | Neden |
|---|---|---|
| Hassasiyet | fp16 + `torch.amp.GradScaler` | T4 (Turing) bf16 desteklemiyor |
| Attention | `F.scaled_dot_product_attention` | FlashAttention 2 Turing'de çalışmıyor; PyTorch bellek dostu çekirdeğe geçer |
| Normalizasyon | RMSNorm fp32'de hesaplanır | fp16 taşmasını önler |
| Logit | Kayıp fp32'de hesaplanır | Sayısal kararlılık |
| Derleme | `torch.compile` | Küçük katmanları birleştirir |

## 1. Ön eğitim (base)

Modele dili öğreten ana eğitim. Girdi, [veri.md](../tasarim/veri.md)'deki karışımdan gelen düz metin.

### Ayarlar (Mozaik-150M)

| Ayar | Değer |
|---|---|
| Blok modu | Kelime sınırlı bloklar (`block_mode = "word"`, 24 konumluk yuva, en az 16 dolu); sabit 16 baytlık bloklar için `block_mode = "fixed"`, `units_per_block = 4`, `max_seq_len = seq_len = 16384` |
| Bağlam | 24.576 konum = 1.024 blok ≈ 20.500 metin baytı (tüm eğitim boyunca); sabit bloklarda 16.384 bayt = 1.024 blok |
| Mikro batch / GPU | 2 dizi (49.152 konum; sabit bloklarda 32.768 bayt) |
| Gradyan biriktirme | `auto`, mikro batch ve GPU sayısına göre ayarlanır (15 GPU için 2 adım) |
| Global batch | Hedef ~60 dizi (~61 bin blok) ≈ **~1,2M metin baytı** (sabit bloklarda ~1M bayt); 15 GPU'da süreç başına 4 dizi |
| Toplam | ~13,5 milyar bayt (parametre başına ~88; %50 TR, %50 EN) |
| Adım sayısı | ~11 bin (sabit bloklarda ~14 bin); `steps = "auto"` dolgu oranını kullanarak tahmin yapar. Asıl sınır metin baytı bütçesidir |
| Optimizer | Hibrit **Muon + AdamW** (`optimizer = "muon"`: 2B gizli matrislerde 5 adımlık Newton-Schulz Muon, birleştirilmiş matrislerin her parçası ayrı; diğer parametrelerde AdamW β₁ 0,9, β₂ 0,95), ağırlık azaltma 0,1 |
| Öğrenme oranı | Tepe 4e-4 |
| Program | WSD: yaklaşık 1.000 adımlık bayt ısınması → sabit → son %10'da doğrusal azalma |
| Yardımcı kayıp ve maske | `z_loss_weight = 1e-4`, MTP kapalı (`mtp_depth = 0`), `<bos>` sınırlarında belge yalıtımı (dikkat maskesi ve yerel katmanlar; [mimari.md](../tasarim/mimari.md)) |
| Gradyan kırpma | 1,0 |
| Checkpoint | 30 dakikada veya 1.000 adımda bir ve aşama sonunda |

### Çalıştırma

```bash
# Several GPUs on one machine; settings from configs/mozaik-150m-base.toml
torchrun --nproc_per_node=<GPUs> \
    scripts/base/train.py --data-dir data/base --checkpoint-dir checkpoints/base

# Resume from the latest checkpoint in --checkpoint-dir
torchrun ... scripts/base/train.py --resume auto

# Evaluate and try it
python scripts/base/evaluate.py
python scripts/base/generate.py
```

### Akış

1. Veri yükleyici her dil ve kaynaktan, [veri.md](../tasarim/veri.md)'deki oranlarla örnekler. Belgeler
   `<eos>` ile biter ve modelin blok düzenine dizilir: kelime sınırlı bloklarda boşluklarda kapanan
   24 konumluk yuvalar, 24.576 konumluk dizilere paketlenir; sabit bloklarda 16'nın katına `<pad>`
   ile tamamlanıp 16.384 baytlık dizilere paketlenir.
2. **Soğuma:** `cooldown_boost > 1` (150M'de `2.0`) ile WSD'nin son %10'unda yüksek kaliteli
   kaynakların payı kendiliğinden artırılır, %50 TR / %50 EN oranı korunur.
3. Sonuç: `checkpoints/base/mozaik-150m-base.pt` (fp32) ve `export_safetensors = true` ile
   `mozaik-150m-base.safetensors` (bf16). Bu model metni tamamlar, ama talimat izlemez.

## 2. Sohbet eğitimi (instruct / SFT)

Base modeli soru-cevap ve sohbet formatına alıştırır. Girdi, [veri.md](../tasarim/veri.md#4-sohbet-eğitimi-sft)'deki
~50 bin konuşma (%50 TR, %50 EN) ve Mozaik kimlik seti.

### Ayarlar

| Ayar | Değer |
|---|---|
| Başlangıç | `mozaik-150m-base.pt` |
| Veri | ~50 bin konuşma, sohbet şablonunda ([tokenizer.md](../tasarim/tokenizer.md#sohbet-şablonu)) |
| Kayıp | Yalnızca asistan mesajlarının baytları ve `<\|end\|>` (`z_loss_weight = 1e-4`, `mtp_weight = 0.0`; MTP'li bir taban modelde başlık dondurulur) |
| Optimizer | AdamW (`optimizer = "adamw"`, ağırlık azaltma 0,0) |
| Tur | 2–3 |
| Öğrenme oranı | Tepe 2e-5, 100 adım ısınma, kosinüs azalma |
| Global batch | Güncelleme başına yaklaşık 65.536 asistan metni baytı |
| Dizi | Blok düzenine dizilince bağlama (kelime sınırlı bloklarda 24.576, sabit bloklarda 16.384 konum) sığmayan konuşmalar elenir. Uzunluğa göre gruplama (bucketing) varsayılan açıktır; `pack_sft = true` kısa konuşmaları blok sınırlarında arka arkaya paketler ve `<\|system\|>` sınırında konuşmaları birbirinden yalıtır (dikkat maskesi ve yerel katmanlar). |

### Çalıştırma

```bash
torchrun ... scripts/sft/train.py --base checkpoints/base/mozaik-150m-base.pt --checkpoint-dir checkpoints/sft
python scripts/sft/evaluate.py
python scripts/sft/chat.py
```

### Akış

1. Her mesaj sonu `<|end|>` ve blok sınırına hizalanır; asistan yanıtı yeni bir blokla başlar.
   Mesaj içinde bloklar modelin blok moduna göre kapanır (kelime sınırlı bloklarda boşluklarda);
   SFT, base modelin blok modunu kullanır.
2. Kullanıcı ve sistem mesajlarının hedefleri maskelenir.
3. Sonuç: `checkpoints/sft/mozaik-150m-chat.pt`.
4. Aşırı ezberlemeyi izlemek için ayrılmış ~1.000 konuşmalık doğrulama kümesinde kayıp takip edilir.

## 3. Ara örnek çıktılar

Her iki eğitimde de model, eğitim sürerken **belirli aralıklarla örnek metin üretir.** Böylece
modelin nasıl geliştiği kayıp sayısının ötesinde gözle de izlenir.

| | Base | SFT |
|---|---|---|
| Sıklık | Her 1.000 adımda (pilotta her 250 adımda) | Her 200 adımda |
| İstemler | Sabit 6 istem: 3 TR, 3 EN, metin başlangıcı | Sabit 6 soru: 3 TR, 3 EN, sohbet şablonunda |
| Örnekleme | Sıcaklık 0,8, top-p 0,95, en fazla 256 bayt | Sıcaklık 0,8, top-p 0,95, en fazla 256 bayt (`sample_bytes`) |

Örnek istemler (`src/mozaik/train/samples.py` içinde sabit):

```
base:  "Türkiye'nin en kalabalık şehri"   "The history of mathematics"
       "Bir varmış bir yokmuş,"           "Once upon a time,"
sft:   "Fotosentez nedir? Kısaca anlat."  "What is the capital of France?"
       "Bana kısa bir şiir yaz."          "Translate to Turkish: Good morning!"
```

- Örnekler yalnızca ana süreçte (rank 0) üretilir; diğer GPU'lar beklemez.
- Çıktı terminalde tqdm çubuğunu bozmadan (`tqdm.write`) gösterilir ve
  `checkpoints/<asama>/samples.jsonl` dosyasına adım numarasıyla eklenir.
- Her istemin kendi sabit tohumu (seed) vardır: `1234 + istemin sırası`. Aynı istem her adımda aynı
  tohumla üretildiği için adımlar arası karşılaştırma kolaylaşır. Tohumlar istemden isteme farklıdır:
  ortak bir tohumda bütün istemler aynı rastgele sayıları kullanır, benzer bir bağlama gelen metinler
  aynı baytları seçip birbirine benzer ve aynı şekilde biter.
- Her örneğin sonunda neden bittiği yazar: `(eos)` (base: model belgeyi bitirdi), `(end)` (SFT: model
  cevabı bitirdi) ya da `(sınır)` (bayt sınırına ulaşıldı). `samples.jsonl`'da aynı bilgi `stop`
  alanındadır: `eos`, `end` ya da `limit`.

## 4. Durdurmak ve devam etmek

Üç eğitimde de terminalde **`q`** (Colab'da ■, terminalde Ctrl+C) o ana kadarki son tamamlanan adımın
checkpoint'ini (`step_XXXXXX.pt` ve `last.pt` veya `latest.json`) kaydedip eğitimi kapatır. Aynı komut yeniden
çalıştırılınca kaldığı yerden devam eder (`resume = "auto"`). Checkpoint başka bir veriyle eğitildiyse
devam edilmez; `--no-resume` ile sıfırdan başlanınca eski eğitim `previous-<tarih>/` klasörüne taşınır. Çok GPU'da `q` isteği her adımda bütün
süreçlerle paylaşılır, böylece hepsi aynı adımda durur. Kod: `src/mozaik/train/stop.py`.

## 5. Canlı BPB

Pilot, base ve SFT eğitimlerinin üçünde de BPB canlı olarak izlenir:

- **İlerleme çubuğunda:** kalan süre her adımda güncellenir. `kayıp` ve `bpb` (eğitim BPB'si = kayıp ÷ ln 2)
  10 adımda bir güncellenir ve **son 10 adımın ortalamasıdır**. Yanlarında `val_bpb` (son doğrulama BPB'si)
  ve öğrenme oranı yer alır.
- **`eval_every` adımda bir** dil bazında doğrulama satırı: `TR · EN · toplam` (SFT'de yalnızca toplam).
  Kaynak bazındaki ayrıntılar `log.jsonl`'a yazılır.
- **Eğitim sonunda** `curves.png`: solda eğitim BPB'si, sağda TR / EN / toplam doğrulama BPB'si.
  Sol panelde alttan üste üç çizgi vardır:

  | Çizgi | Görünüm | Veri |
  |---|---|---|
  | Her adım | Açık gri, ince | `log.jsonl`'daki `losses`: her adımın kaybı |
  | SMA | Turuncu, kalın | Her adımın kayan ortalaması; pencere son adımın %1'i, en az 1 adım |
  | 10 adımlık ortalama | Mavi, ince | Çubuktaki değer |

  SMA penceresi kelime sınırlı pilotta (~6.200 adım) 62, sabit bloklu pilotta (~7.800 adım) 78,
  150M ön eğitimde (~11.000 adım) ~110 adımdır. Pencere dolana kadar eldeki adımların ortalaması
  alınır, çizgi ilk adımdan başlar. `losses` alanı olmayan eski kayıtlarda gri çizgi çizilmez;
  SMA kayıttaki değerlerden, her satır kapsadığı adım sayısıyla ağırlıklandırılarak hesaplanır.

Örnek görünüm:

```
──── adım 6000 ────
[TR] Türkiye'nin en kalabalık şehri İstanbul'dur. Şehir, Asya ile Avrupa arasında…
[EN] Once upon a time, there was a little fox who lived near the river…
doğrulama BPB (adım 6000): TR 1.224 · EN 1.198 · toplam 1.211
eğitim:  55%|█████▌    | 6000/10950 [1:20:35<1:06:29, 1.24adım/s, kayıp=0.834, bpb=1.203, val_bpb=1.211, lr=6.0e-04]
```

## Kod

```
src/mozaik/train/
├── trainer.py      # TrainConfig, Trainer: DDP, karma hassasiyet, tqdm, doğrulama, örnekler, checkpoint
├── optim.py        # Hibrit Muon + AdamW optimizatörü (saf PyTorch, Newton-Schulz)
├── schedule.py     # WSD (base) ve kosinüs (SFT) öğrenme oranı
├── checkpoint.py   # kaydet/yükle (atomik), dışa aktar (.pt / .safetensors), en son checkpoint
├── samples.py      # sabit TR/EN istemler ve örnek üretimi
├── run_config.py   # configs/*.toml okuma
├── autoconf.py     # "auto" batch ve adım sayısı
├── runtime.py      # ön yükleme, performans ölçümleri ve EMA
├── search.py       # sıralı öğrenme oranı denemeleri
├── curves.py       # log.jsonl okuma, curves.png
└── stop.py         # q ile durdurma (terminal)

src/mozaik/cli/     # scripts/{data,pilot,base,sft} betiklerinin ortak kodu
```

- Ayarlar `configs/*.toml` dosyalarından `load_run_config` ile okunur; komut satırından gelenler üstüne yazılır ([yapilandirma.md](yapilandirma.md)).
- Hassasiyet `auto`: CUDA'da Ampere ve sonrası (L4, A100) bf16, T4 fp16 + GradScaler, CPU fp32.
- Ağırlık azaltma 2B gizli matrislere ve 3B `CausalDWConv` ağırlıklarına uygulanır (normlar, bias'lar, gömmeler, `lm_head`, konum gömmeleri ve başlangıç vektörleri hariç).
- `resume="auto"`, `last.pt` veya `latest.json` ile son kaydı bulur. Ön eğitimde her sürecin
  kaynak ve belge konumu geri yüklenir. SFT'de tur ve tur içindeki konum hesaplanır.
  Geçiş ve profil seçenekleri için [optimizasyon kılavuzuna](optimizasyon.md) bakın.
- CPU testinde (`tests/train/test_trainer.py`) küçük model kaybı belirgin düşürüyor, kaldığı yerden
  devam ediyor ve SFT base modelin üzerinden çalışıyor.

## Süre

| Aşama | Veri | Donanım | Süre |
|---|---:|---|---:|
| Pilot (Mozaik-20M) | ~2 GB | 1 × L4 | ~2 saat |
| Ön eğitim (Mozaik-150M) | ~13,5 milyar bayt | henüz belli değil | donanıma bağlı |
| SFT | ~50 bin konuşma × 2–3 tur | henüz belli değil | donanıma bağlı |

Ön eğitim kelime sınırlı bloklarla ~1,50×10¹⁸ FLOP (sabit bloklarla ~1,46×10¹⁸) gerektirir; eski
300M planının (~4,1×10¹⁸) yaklaşık üçte biri.

## İzleme

- Çubukta: kalan süre her adımda; kayıp, BPB, son doğrulama BPB'si ve öğrenme oranı 10 adımda bir.
  Sonlu kayıp ve gradyan kontrolü her güncellemeden önce bütün süreçlerde yapılır.
- `log.jsonl`'da 10 adımda bir satır (`log_every`):

  | Alan | İçerik |
  |---|---|
  | `loss`, `bpb` | Satırın kapsadığı adımların ortalama kaybı ve BPB'si |
  | `losses` | Aynı adımların tek tek kayıpları |
  | `grad_norm` | Gradyan normlarının ortalaması; fp16'da taşan (`inf`, GradScaler'ın atladığı) adımlar hariç |
  | `grad_norm_max` | En büyük gradyan normu; tek adımlık sıçramaları gösterir |
  | `lr`, `bytes_per_s`, `scale` | Öğrenme oranı, saniyedeki metin baytı, GradScaler ölçeği |
  | `text_bpb`, `text_bytes_per_s`, `positions_per_s`, `padding_ratio` | Gerçek metin BPB'si, metin baytı/s, konum/s ve dolgu oranı |

  Her checkpoint kaydından (süreye ya da adıma bağlı, `q`, kesme, eğitim sonu) önce de o ana kadarki
  adımlar kısa bir satır olarak yazılır. Devam ederken checkpoint'ten sonraki satırlar silindiği için
  her adım `losses` içinde tam bir kez bulunur: kayıttan adım düşmez, adım iki kez yazılmaz.
- `eval_every` adımda bir: dil ve kaynak bazında doğrulama BPB'si; `sample_every` adımda bir örnek çıktılar.
- Kayıp birden düşerse nedensellik sızıntısından şüphelenilir ve test çalıştırılır.
- İlerleme tqdm ile yalnızca ana süreçte gösterilir ([gelistirme.md](../gelistirme/gelistirme.md#betikler-ve-ilerleme-göstergesi)).
- Değerlendirme: [degerlendirme.md](../kullanim/degerlendirme.md). Eğitilen modeli kullanmak: [cikarim.md](../kullanim/cikarim.md).
