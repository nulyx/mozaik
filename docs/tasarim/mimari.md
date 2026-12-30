# Mozaik Mimarisi

Mozaik, UTF-8 baytları üzerinde çalışan **hiyerarşik** bir dil modelidir. Baytlar iki aşamada
16 kat sıkıştırılır, büyük global transformer bu bloklar üzerinde çalışır, ardından iki aşamalı
bir yerel decoder blokları tekrar baytlara açar.

```mermaid
flowchart LR
    T["Baytlar<br/>(B, 16384)"] --> E["Bayt gömmesi<br/>d=384"]
    E --> E1["Encoder 1<br/>bayt düzeyi"]
    E1 --> S1["4× küçültme<br/>(B, 4096, 640)"]
    S1 --> E2["Encoder 2<br/>birim düzeyi"]
    E2 --> S2["4× küçültme<br/>(B, 1024, 1024)"]
    S2 --> G["Global transformer<br/>24 katman"]
    G --> D2["Decoder 2<br/>birim düzeyi"]
    D2 --> D1["Decoder 1<br/>bayt düzeyi"]
    D1 --> L["Bayt olasılıkları<br/>(B, 16384, 272)"]
```

Üç çözünürlük düzeyi vardır:

| Düzey | Birim | Uzunluk (bağlam) | Kabaca |
|---|---|---:|---|
| Bayt | 1 bayt | 16.384 | Harf |
| Birim | 4 bayt | 4.096 | Hece ya da kısa kelime parçası |
| Blok | 16 bayt | 1.024 | ~2,3 Türkçe kelime |

## Yapılandırmalar

| Ayar | Mozaik-300M | Mozaik-20M (pilot) |
|---|---:|---:|
| Sözlük (`V`) | 272 | 272 |
| Bağlam (bayt / blok) | 16.384 / 1.024 | 16.384 / 1.024 |
| Sıkıştırma | 4 × 4 = 16 | 4 × 4 = 16 |
| Bayt boyutu (`d1`) | 384 | 192 |
| Birim boyutu (`d2`) | 640 | 320 |
| Global boyut (`dg`) | 1.024 | 512 |
| Encoder 1 / Encoder 2 katmanı | 2 / 2 | 2 / 2 |
| Global katman | 24 | 6 |
| Global head / KV head | 16 / 4 | 8 / 2 |
| Global MLP (SwiGLU) | 2.816 | 1.408 |
| Decoder 2 / Decoder 1 katmanı | 2 / 3 | 2 / 2 |
| Bayt MLP / Birim MLP | 1.024 / 1.792 | 512 / 896 |
| Konvolüsyon çekirdeği (bayt / birim) | 7 / 5 | 7 / 5 |

### Parametre sayıları

| Parça | Mozaik-300M | Mozaik-20M |
|---|---:|---:|
| Bayt gömmesi | 0,10M | 0,05M |
| Encoder (iki aşama + küçültmeler) | 12,86M | 3,22M |
| Global transformer | 270,59M | 16,92M |
| Yerel decoder (iki aşama, konuma özel projeksiyon) | 14,05M | 3,22M |
| Çıkış katmanı (`lm_head`, bağımsız) | 0,10M | 0,05M |
| **Toplam** | **297,71M** | **23,46M** |

İsteğe bağlı MTP başlığı (`mtp_depth = 1`, yalnızca eğitimde) açılırsa +1,48M / +0,37M eklenir;
varsayılan olarak kapalıdır (aşağıda "Eğitim").

### İşlem maliyeti

| | Mozaik-300M | Mozaik-20M |
|---|---:|---:|
| Bayt başına çarpma-toplama | ~27,2M | ~3,4M |
| Ön eğitim (~26,7 milyar bayt, parametre başına ~90) | 4,35×10¹⁸ FLOP | — |
| Pilot (~2 milyar bayt) | — | 4,1×10¹⁶ FLOP |

İşlemin ~%63'ü global transformer'da (16 baytta bir çalışır), kalanı yerel katmanlarda.
Ön eğitimin süresi seçilecek donanıma bağlı (henüz belli değil). Bayt düzeyindeki katmanlar küçük
matrislerle uzun diziler üzerinde çalıştığı için GPU'lar tepe verimlerinin epey altında çalışır.
Donanım ve eğitim ayarları: [egitim.md](../egitim/egitim.md).

## Parçalar

### Ortak katman

Encoder ve decoder katmanları ConvNeXt benzeri, ön normalizasyonlu iki alt bloktan oluşur:

```
x = x + CausalDWConv(RMSNorm(x))     # depthwise causal convolution
x = x + SwiGLU(RMSNorm(x))
```

Nedensel konvolüsyon yalnızca sola dolgu yapar; her pozisyon kendisini ve öncesini görür.

### 1. Encoder (iki aşama)

```
x = E[byte_ids]                               # (B, 16384, 384)
x = encoder1(x)                               # 2 layers, kernel 7
u = rms_norm(W1 @ x.reshape(B, 4096, 4*384))  # 4x -> (B, 4096, 640)   "units"
u = encoder2(u)                               # 2 layers, kernel 5
b = rms_norm(W2 @ u.reshape(B, 1024, 4*640))  # 4x -> (B, 1024, 1024)  "blocks"
```

Küçültme, 4 komşu vektörün uç uca eklenip doğrusal katmandan geçmesidir (çekirdeği ve adımı 4
olan konvolüsyonla aynı şey). Kademeli sıkıştırma, tek adımda 16× küçültmeden daha kolay öğrenilir.

### 2. Global transformer

Llama tarzı standart decoder (hece tasarımıyla aynı):

- Ön normalizasyon (`F.rms_norm`, fp32), bias yok
- Önbellekli RoPE (θ = 100.000) + isteğe bağlı YaRN bağlam uzatma (`rope_scale > 1.0`), 1.024 blok pozisyonu
- Paketli eğitimde/SFT'de belge-içi dikkat maskesi (`<bos>` ve `<|system|>` sınırlarında önceki belgelere dikkat kapatılır; tek belgede hızlı `is_causal=True` yolu kullanılır). Yerel katmanlar da sınırı geçmez (aşağıda "Paketli dizilerde belge yalıtımı")
- Birleştirilmiş QKV projeksiyonu (`wqkv`) ve GQA: 16 sorgu head'i, 4 KV head'i, head boyutu 64
- QK-norm
- Birleştirilmiş kapılı SwiGLU MLP (`w_gate_up` + `w_down`)
- Doğal SDPA GQA (`F.scaled_dot_product_attention(..., enable_gqa=True)`): Ampere ve sonrasında
  FlashAttention; T4'te (Turing) otomatik olarak bellek dostu attention çekirdeği, ek KV kopyası yok

```
h = global_transformer(b)                     # (B, 1024, 1024)
```

### 3. Bir blok kaydırma

Global transformer'ın blok `j` çıktısı blok 0..`j`'yi görmüştür; **blok `j+1`'i tahmin etmek**
için kullanılır. Çıktı bir blok sağa kaydırılır, ilk bloğa öğrenilen bir başlangıç vektörü konur:

```
summary = concat([s_start], h[:, :-1])        # (B, 1024, 1024)
```

### 4. Decoder 2 (birim düzeyi)

Blok `j`'nin `k`. biriminin (k ∈ 0..3) girdisi:

```
g2[j, k] = u_enc[prev_unit]                   # from the encoder, shifted by one unit
         + (W_summary @ summary[j])[k]        # per-unit slice from block summary (4 x d_unit)
         + P2[k]                              # unit position within the block
y2 = decoder2(g2)                             # 2 layers, kernel 5 -> (B, 4096, 640)
```

"Önceki birim", encoder'ın gerçek baytlardan ürettiği bir önceki birim vektörüdür (Encoder 2
çıktısı). Böylece decoder, blok içinde önceki birimlerin ne olduğunu bilir. `W_summary` tek seferde
4 ayrı birim dilimi (`d_global → 4 × d_unit`) üretir; üretimde bu 4 dilim blok başında bir kez
hesaplanıp önbelleklenir.

### 5. Decoder 1 (bayt düzeyi)

Birim `m`'nin `i`. baytının (i ∈ 0..3) girdisi:

```
g1[m, i] = E[prev_byte]                       # true previous byte, shifted by one
         + (W_unit @ y2[m])[i]                # per-byte slice from unit context (4 x d_byte)
         + P1[i]                              # byte position within the unit
y1 = decoder1(g1)                             # 3 layers, kernel 7
logits = lm_head(rms_norm(y1))                # (B, 16384, 272), untied from E
# Eğitimde isteğe bağlı 1 adımlık MTP (DeepSeek-V3 tarzı, varsayılan kapalı):
# h_mtp = MTPModule(y1[:, :-1], E[byte_ids[:, :-1]]) -> lm_head(h_mtp)
```

Konvolüsyonlar birim ve blok sınırlarında durmaz, tüm dizi üzerinde kayar. Decoder 1'in 3
katmanı × çekirdek 7, her bayta **son 19 baytı** görme imkânı verir; sınırlardaki kopukluğu kapatır.

Encoder 4 konumu birleştirip sıkıştırırken, decoder tek vektörü 4 konum için 4 ayrı alt-vektöre
açar (MegaByte tarzı). Üretimde `W_summary` 16 baytta bir, `W_unit` 4 baytta bir çalışır; tekil
bayt adımlarında yalnızca önceden projekte edilmiş dilim okunur.

## Uygulama notları

- `forward(ids)` çıktısı girdiyle hizalıdır: `logits[:, t]`, `ids[:, t]`'yi `ids[:, :t]`'den tahmin eder.
  Kaydırma modelin içinde yapıldığı için kaybın hedefleri girdinin kendisidir.
- Her konvolüsyon bloğu bir **durum** (son `k−1` girdi) alır ve döndürür. Eğitimde durum yoktur
  (`F.pad` ile sıfır sol dolgu); üretimde aynı kod tek bir yeni pozisyonu işler. Attention katmanı
  KV önbelleğini destekler.
- Gradient checkpointing yalnızca bayt düzeyindeki konvolüsyon yığınlarında açılır
  (`set_gradient_checkpointing`).
- Gerçek parametre sayıları: Mozaik-300M **297,712M**, Mozaik-20M **23,465M** (`count_parameters`,
  bellek ayırmadan hesaplar; MTP kapalı).
- **Geriye uyumluluk notu:** `v0.8.30+` ile birleştirilmiş QKV (`wqkv`), birleştirilmiş SwiGLU
  (`w_gate_up`), bağımsız `lm_head`, MTP başlığı ve standart konuma özel decoder projeksiyonlarına
  geçildiği için `v0.8.29` ve öncesi eski pilot checkpoint'leri (`mozaik-20m-v1`) güncel kodla
  doğrudan yüklenemez.

## Nedensellik

| Bileşen | Gördüğü |
|---|---|
| Encoder (blok `j`) | Blok `j` ve öncesindeki baytlar |
| Global (blok `j` çıktısı) | Blok 0..`j` |
| Kaydırılmış özet (blok `j`) | Blok 0..`j−1` |
| Decoder 2 (birim `m`) | Birim 0..`m−1` (encoder) + blok özeti |
| Decoder 1 (bayt `t`) | Bayt 0..`t−1` + kendi biriminin Decoder 2 çıktısı |

**Test:** Rastgele bir girdide `t` pozisyonundan sonraki baytları değiştirmek, `t` ve öncesindeki
pozisyonların logit'lerini **hiç** değiştirmemelidir. Bu test her mimari değişikliğinde çalışır.

## Blok hizalaması

- Belge ya da mesaj sonu blok ortasına gelirse bloğun kalanı `<pad>` ile 16'nın katına tamamlanır;
  `<pad>` hedeflerinin kaybı maskelenir. Her belge ve mesaj yeni bir blokla başlar.
- Ön eğitim dizileri 16.384 baytlık parçalara paketlenir.

## Kayıp ve başlatma

```
loss = cross_entropy(logits, targets, ignore_index=PAD)
     + z_loss_weight * mean(logsumexp(logits)^2)
     + mtp_weight * mtp_cross_entropy
```

- Kayıp, `z_loss` (`1e-4`) ve RMSNorm fp32'de hesaplanır; loglanan kayıp ve BPB saf cross-entropy'dir.
- MTP terimi varsayılan olarak yoktur (`mtp_depth = 0`). Global model zaten her blokta sonraki 16
  baytı öngördüğü için MTP'nin katkısı belirsiz, maliyeti ise eğitim hesabının ~%6'sı (300M; 20M'de
  ~%13). Kodu duruyor: `mtp_depth = 1` ve `mtp_weight = 0.1` ile açılır.
- Optimizatör: ön eğitimde hibrit **Muon + AdamW** (`optimizer = "muon"`, 2B gizli matrislerde 5
  adımlık Newton-Schulz ortogonalizasyonu, diğer parametrelerde AdamW); SFT'de **AdamW** (veya
  `--optimizer adamw|muon`). Hız için birleştirilmiş matrislerin (QKV, SwiGLU gate/up, decoder'ın
  konuma özel yuvaları) her parçası Muon'da ayrı bir katman gibi ortogonalleştirilir.
- Ağırlıklar: normal dağılım, std 0,02. Artık dallarının çıkış projeksiyonları: std 0,02 / √(2 × katman).
- RMSNorm ağırlıkları 1; başlangıç vektörü std 0,02.

### Paketli dizilerde belge yalıtımı

Ön eğitimde 16.384 baytlık bir dizide birkaç belge, paketli SFT'de birkaç konuşma arka arkaya
durur. Her belge `<bos>`, her konuşma `<|system|>` ile bir blok sınırında başlar ve eğitimde tek
başına işlenmiş gibi hesaplanır; yani üretimdeki temiz başlangıçla aynıdır:

- Global transformer: belge-içi dikkat maskesi.
- Encoder ve decoder konvolüsyonları: yeni belgenin ilk `kernel − 1` konumu önceki belgeyi okumaz
  (`layers.Boundaries`). Düzeltme yalnızca blok sınırlarında hesaplanır; Mozaik-20M'de CPU'da ölçülen
  ek maliyet ~%2.
- Decoder'da belgenin ilk bloğu, birimi ve baytı önceki belgenin çıktıları yerine `block_start`,
  `unit_start` ve `byte_start` vektörlerini alır. MTP başlığı da aynı sınırları kullanır.
- Tek istisna sınır konumunun kendisidir: hedefi (`<bos>` / `<|system|>`) hiçbir kayıpta öğrenilmez.
- Koşul: konvolüsyonlar bir bloktan geriye uzanmaz (`byte_kernel − 1 ≤ 16`, `unit_kernel − 1 ≤ 4`);
  `MozaikConfig` bunu denetler.

Testler `tests/model/test_packing.py`'dedir: paketli dizideki her belge, tek başına çalıştırılan
belgeyle aynı logit'leri verir.

## Üretim

Global transformer'a KV önbelleği, konvolüsyonlara durum önbelleği tutulur. Ayrıntılar ve
optimizasyonlar: [cikarim.md](../kullanim/cikarim.md).

```
1. İstemi baytlara çevir. Tam blokları encoder → global'den geçir.
2. Son tam bloğun çıktısı = mevcut bloğun özeti.
3. Decoder 2 ile mevcut birimin bağlamını hesapla.
4. Decoder 1 ile birimin baytlarını tek tek üret. <eos> ya da <|end|> gelirse dur.
5. Birim dolunca encoder'dan geçir; 4 birim (bir blok) dolunca global'i 1 adım ilerlet.
```

| Parça | Ne sıklıkla çalışır? |
|---|---|
| Global transformer | 16 baytta bir |
| Decoder 2 | 4 baytta bir |
| Decoder 1 | Her baytta |

Yarım blok ya da birim için `<pad>` gerekmez; decoder zaten bayt bayt çalışır. Sohbette istem
`<|end|>` ve blok sınırıyla biter, asistan yanıtı yeni bir blokla başlar.

## Pilot (Mozaik-20M)

Ayrıntılar: [pilot.md](../egitim/pilot.md). Pilot, ana modelle **aynı mimariyi** (bayt + 16×) küçük ölçekte dener; başka model ya da
sıkıştırma oranıyla karşılaştırma yapılmaz. Amaç:

- Kodun, veri hattının ve nedenselliğin doğru çalıştığını göstermek.
- Kaybın ve BPB'nin düzgün düştüğünü, ara örnek çıktıların anlamlılaştığını görmek.
- Bellek, hız ve hiperparametreleri (öğrenme oranı, batch) 300M'den önce ayarlamak.

Ana ölçüt **bayt başına bit (BPB)**, dil ve kaynak bazında.

## Modül yapısı

```
src/mozaik/model/
├── config.py         # MozaikConfig (dataclass); hazır ayarlar: mozaik-300m, mozaik-20m, mozaik-tiny (testler)
├── layers.py         # RMSNorm, SwiGLU, CausalDWConv, RoPE, Attention
├── encoder.py        # ByteEncoder: gömme + iki aşama + küçültmeler
├── global_model.py   # GlobalTransformer
├── decoder.py        # LocalDecoder: birim düzeyi + bayt düzeyi
└── model.py          # MozaikModel, lm_loss, count_parameters
```

Önbellekli üretim `src/mozaik/inference/` altındadır (bkz. [cikarim.md](../kullanim/cikarim.md)).

```
tests/model/
├── test_shapes.py         # her parçanın tensör şekilleri
├── test_causality.py      # gelecek değişince geçmiş logit'ler aynı kalmalı
└── test_params.py         # parametre sayısı bu belgedeki tabloyla uyumlu
```
