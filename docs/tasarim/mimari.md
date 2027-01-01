# Mozaik Mimarisi

Mozaik, UTF-8 baytları üzerinde çalışan **hiyerarşik** bir dil modelidir. Baytlar iki aşamada
bloklara sıkıştırılır, büyük global transformer bu bloklar üzerinde çalışır, ardından iki aşamalı
bir yerel decoder blokları tekrar baytlara açar.

Blok düzeni `block_mode` ayarıyla seçilir ([tokenizer.md](tokenizer.md#blok-hizalaması)):

- **Kelime sınırlı bloklar (varsayılan, `"word"`):** Blok 24 konumluk bir yuvadır (6 birim); en az
  16 konum dolduktan sonra gelen ilk boşlukta (ya da `<eos>` / `<|end|>`'te) kapanır, kalanı
  `<pad>` olur. Kelimeler blok başında açılır; blok başına ortalama ~20 metin baytı düşer.
- **Sabit bloklar (`"fixed"`):** Blok her zaman 16 bayttır (4 birim); 16 kat sıkıştırma.

Model kodu iki modda aynıdır; yalnızca `units_per_block` (6 / 4) ve bağlam uzunluğu değişir.
Dolgu konumları da modelden geçer (kayıpları maskelenir), bu yüzden şekiller konum sayısıyla verilir.

<p align="center">
<img src="../assets/mimari.svg" alt="Mozaik mimarisi: kelime sınırlı blokta en çok 24 baytlık bir yuva iki aşamada bir bloğa sıkıştırılır; sabit modda blok 16 bayttır" width="100%">
</p>

```mermaid
flowchart LR
    T["Konumlar<br/>(B, 24576)"] --> E["Bayt gömmesi<br/>d=384"]
    E --> E1["Encoder 1<br/>bayt düzeyi"]
    E1 --> S1["4× küçültme<br/>(B, 6144, 640)"]
    S1 --> E2["Encoder 2<br/>birim düzeyi"]
    E2 --> S2["6× küçültme<br/>(B, 1024, 768)"]
    S2 --> G["Global transformer<br/>20 katman"]
    G --> D2["Decoder 2<br/>birim düzeyi"]
    D2 --> D1["Decoder 1<br/>bayt düzeyi"]
    D1 --> L["Bayt olasılıkları<br/>(B, 24576, 272)"]
```

Şekiller varsayılan kelime sınırlı bloklar içindir; sabit modda `(B, 16384)` → `(B, 4096, 640)` →
4× küçültme → `(B, 1024, 768)` olur.

Üç çözünürlük düzeyi vardır:

| Düzey | Birim | Bağlam: kelime sınırlı / sabit | Kabaca |
|---|---|---:|---|
| Bayt | 1 konum | 24.576 (~20.500 metin baytı) / 16.384 | Harf |
| Birim | 4 konum | 6.144 / 4.096 | Hece ya da kısa kelime parçası |
| Blok | ≤ 24 baytlık yuva (ort. ~20 bayt) / 16 bayt | 1.024 / 1.024 | ~3 / ~2,3 Türkçe kelime |

## Yapılandırmalar

| Ayar | Mozaik-150M | Mozaik-20M (pilot) |
|---|---:|---:|
| Sözlük (`V`) | 272 | 272 |
| Blok modu (`block_mode`) | `"word"` | `"word"` (karşılaştırma: `pilot-fixed.toml`, `"fixed"`) |
| Blok: birim × bayt | 6 × 4 = 24 konumluk yuva, en az 16 dolu (`word_min_fill`) | aynı |
| Bağlam (konum / blok) | 24.576 / 1.024 | 24.576 / 1.024 |
| Sabit modda blok ve bağlam | 4 × 4 = 16 bayt; 16.384 / 1.024 | aynı |
| Bayt boyutu (`d1`) | 384 | 192 |
| Birim boyutu (`d2`) | 640 | 320 |
| Global boyut (`dg`) | 768 | 512 |
| Encoder 1 / Encoder 2 katmanı | 2 / 2 | 2 / 2 |
| Global katman | 20 | 6 |
| Global head / KV head | 12 / 4 | 8 / 2 |
| Global MLP (SwiGLU) | 2.048 | 1.408 |
| Decoder 2 / Decoder 1 katmanı | 2 / 3 | 2 / 2 |
| Bayt MLP / Birim MLP | 1.024 / 1.792 | 512 / 896 |
| Konvolüsyon çekirdeği (bayt / birim) | 7 / 5 | 7 / 5 |

### Parametre sayıları

| Parça | Mozaik-150M (kelime sınırlı) | Mozaik-20M (kelime sınırlı) | Mozaik-150M (sabit) | Mozaik-20M (sabit) |
|---|---:|---:|---:|---:|
| Bayt gömmesi | 0,10M | 0,05M | 0,10M | 0,05M |
| Encoder (iki aşama + küçültmeler) | 13,19M | 3,55M | 12,21M | 3,22M |
| Global transformer | 125,86M | 16,92M | 125,86M | 16,92M |
| Yerel decoder (iki aşama, konuma özel projeksiyon) | 14,38M | 3,55M | 13,40M | 3,22M |
| Çıkış katmanı (`lm_head`, bağımsız) | 0,10M | 0,05M | 0,10M | 0,05M |
| **Toplam** | **153,65M** | **24,12M** | **151,68M** | **23,46M** |

Kelime sınırlı bloklardaki fark yalnızca blok düzeyindeki projeksiyonlardır: ikinci küçültme
(6 × 640 → 768) ve decoder'ın blok özetinden birim dilimleri açan projeksiyonu (768 → 6 × 640).

İsteğe bağlı MTP başlığı (`mtp_depth = 1`, yalnızca eğitimde) açılırsa +1,48M / +0,37M eklenir
(iki modda aynı); varsayılan olarak kapalıdır (aşağıda "Eğitim").

### İşlem maliyeti

| | Mozaik-150M (kelime sınırlı) | Mozaik-20M (kelime sınırlı) | Mozaik-150M (sabit) | Mozaik-20M (sabit) |
|---|---:|---:|---:|---:|
| Konum başına çarpma-toplama | ~15,4M | ~3,0M | ~18,1M | ~3,4M |
| Metin baytı başına (kelime sınırlıda × ~1,2 konum) | ~18,5M | ~3,6M | ~18,1M | ~3,4M |
| Ön eğitim (~13,5 milyar bayt, parametre başına ~88) | ~1,50×10¹⁸ FLOP | — | ~1,46×10¹⁸ FLOP | — |
| Pilot (~2 milyar bayt) | — | ~4,3×10¹⁶ FLOP | — | 4,0×10¹⁶ FLOP |

Global transformer blok başına bir kez çalışır. Kelime sınırlı bloklarda blok ~20 metin baytı
taşıdığı için global transformer'ın metin baytı başına maliyeti ~%20 düşer; buna karşılık dolgu
konumları yerel katmanların maliyetini ~%20 artırır. İkisi 150M'de neredeyse dengelenir: kelime
sınırlı bloklar ~%2 daha fazla hesap yapar (yerel katmanların ağır bastığı 20M'de ~%7; global payın
büyük olduğu eski 300M planında ise ~%5 daha azdı). İşlemin payı global transformer'da kelime
sınırlı bloklarda ~%34, sabit bloklarda ~%43 (150M). Sayılar dikkat skorlarını saymaz. Ölçüm, dolgu oranı
1,2 konum / bayt (proje belgelerinde ölçülen) kabulüyle yapıldı; asıl oran veriye göre değişir.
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
x = E[byte_ids]                               # (B, 24576, 384)  word blocks; fixed: 16384
x = encoder1(x)                               # 2 layers, kernel 7
u = rms_norm(W1 @ x.reshape(B, 6144, 4*384))  # 4x -> (B, 6144, 640)   "units"
u = encoder2(u)                               # 2 layers, kernel 5
b = rms_norm(W2 @ u.reshape(B, 1024, 6*640))  # 6x -> (B, 1024, 768)   "blocks"; fixed: 4x
```

Küçültme, komşu vektörlerin uç uca eklenip doğrusal katmandan geçmesidir (çekirdeği ve adımı
küçültme oranı olan konvolüsyonla aynı şey): baytlardan birime 4, birimlerden bloğa kelime sınırlı
bloklarda 6, sabit bloklarda 4. Kademeli sıkıştırma, tek adımda küçültmeden daha kolay öğrenilir.
Dolgu konumları da encoder'dan geçer; kayıpları maskelendiği için model onları tahmin etmeyi
öğrenmez, yalnızca bloğun "boş" kalan kısmı olarak görür.

### 2. Global transformer

Llama tarzı standart decoder (hece tasarımıyla aynı):

- Ön normalizasyon (`F.rms_norm`, fp32), bias yok
- Önbellekli RoPE (θ = 100.000) + isteğe bağlı YaRN bağlam uzatma (`rope_scale > 1.0`), 1.024 blok pozisyonu (iki modda aynı)
- Paketli eğitimde/SFT'de belge-içi dikkat maskesi (`<bos>` ve `<|system|>` sınırlarında önceki belgelere dikkat kapatılır; tek belgede hızlı `is_causal=True` yolu kullanılır). Yerel katmanlar da sınırı geçmez (aşağıda "Paketli dizilerde belge yalıtımı")
- Birleştirilmiş QKV projeksiyonu (`wqkv`) ve GQA: 12 sorgu head'i, 4 KV head'i, head boyutu 64
- QK-norm
- Birleştirilmiş kapılı SwiGLU MLP (`w_gate_up` + `w_down`)
- Doğal SDPA GQA (`F.scaled_dot_product_attention(..., enable_gqa=True)`): Ampere ve sonrasında
  FlashAttention; T4'te (Turing) otomatik olarak bellek dostu attention çekirdeği, ek KV kopyası yok

```
h = global_transformer(b)                     # (B, 1024, 768)
```

### 3. Bir blok kaydırma

Global transformer'ın blok `j` çıktısı blok 0..`j`'yi görmüştür; **blok `j+1`'i tahmin etmek**
için kullanılır. Çıktı bir blok sağa kaydırılır, ilk bloğa öğrenilen bir başlangıç vektörü konur:

```
summary = concat([s_start], h[:, :-1])        # (B, 1024, 768)
```

### 4. Decoder 2 (birim düzeyi)

Blok `j`'nin `k`. biriminin (kelime sınırlı bloklarda k ∈ 0..5, sabit bloklarda k ∈ 0..3) girdisi:

```
g2[j, k] = u_enc[prev_unit]                   # from the encoder, shifted by one unit
         + (W_summary @ summary[j])[k]        # per-unit slice from block summary (6 x d_unit; fixed: 4)
         + P2[k]                              # unit position within the block
y2 = decoder2(g2)                             # 2 layers, kernel 5 -> (B, 6144, 640); fixed: 4096
```

"Önceki birim", encoder'ın gerçek baytlardan ürettiği bir önceki birim vektörüdür (Encoder 2
çıktısı). Böylece decoder, blok içinde önceki birimlerin ne olduğunu bilir. `W_summary` tek seferde
bloğun her birimi için ayrı bir dilim (`d_global → 6 × d_unit`, sabit modda `4 × d_unit`) üretir;
üretimde bu dilimler blok başında bir kez hesaplanıp önbelleklenir.

### 5. Decoder 1 (bayt düzeyi)

Birim `m`'nin `i`. baytının (i ∈ 0..3) girdisi:

```
g1[m, i] = E[prev_byte]                       # true previous byte, shifted by one
         + (W_unit @ y2[m])[i]                # per-byte slice from unit context (4 x d_byte)
         + P1[i]                              # byte position within the unit
y1 = decoder1(g1)                             # 3 layers, kernel 7
logits = lm_head(rms_norm(y1))                # (B, 24576, 272), untied from E; fixed: 16384
# Eğitimde isteğe bağlı 1 adımlık MTP (DeepSeek-V3 tarzı, varsayılan kapalı):
# h_mtp = MTPModule(y1[:, :-1], E[byte_ids[:, :-1]]) -> lm_head(h_mtp)
```

Konvolüsyonlar birim ve blok sınırlarında durmaz, tüm dizi üzerinde kayar. Decoder 1'in 3
katmanı × çekirdek 7, her bayta **son 19 baytı** görme imkânı verir; sınırlardaki kopukluğu kapatır.

Encoder komşu konumları birleştirip sıkıştırırken, decoder tek vektörü her konum için ayrı
alt-vektörlere açar (MegaByte tarzı). Üretimde `W_summary` blokta bir (kelime sınırlı bloklarda
ortalama ~20 baytta, sabit bloklarda 16 baytta bir), `W_unit` 4 konumda bir çalışır; tekil bayt
adımlarında yalnızca önceden projekte edilmiş dilim okunur.

## Uygulama notları

- `forward(ids)` çıktısı girdiyle hizalıdır: `logits[:, t]`, `ids[:, t]`'yi `ids[:, :t]`'den tahmin eder.
  Kaydırma modelin içinde yapıldığı için kaybın hedefleri girdinin kendisidir.
- Her konvolüsyon bloğu bir **durum** (son `k−1` girdi) alır ve döndürür. Eğitimde durum yoktur
  (`F.pad` ile sıfır sol dolgu); üretimde aynı kod tek bir yeni pozisyonu işler. Attention katmanı
  KV önbelleğini destekler.
- Geri geçişte yeniden hesaplama bayt yığınları (`gradient_checkpointing`), birim
  yığınları (`checkpoint_unit`) ve her N'inci global katman (`checkpoint_global_every`)
  için ayrı ayrı ayarlanır.
- Gerçek parametre sayıları: kelime sınırlı bloklarla (varsayılan) Mozaik-150M **153,646M**,
  Mozaik-20M **24,121M**; sabit bloklarla **151,678M** ve **23,465M** (`count_parameters`, bellek
  ayırmadan hesaplar; MTP kapalı).
- **Blok modu geriye uyumluluğu:** `block_mode` alanı olmayan (`v0.8.35` öncesi) checkpoint
  ayarları sabit 16 baytlık bloklarla (`units_per_block = 4`, `max_seq_len = 16384`) yüklenir.
- **Geriye uyumluluk notu:** `v0.8.30+` ile birleştirilmiş QKV (`wqkv`), birleştirilmiş SwiGLU
  (`w_gate_up`), bağımsız `lm_head`, MTP başlığı ve standart konuma özel decoder projeksiyonlarına
  geçildiği için `v0.8.29` ve öncesi eski pilot checkpoint'leri (v1 pilot; Hugging Face reposunun geçmişinde) güncel kodla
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

- **Kelime sınırlı bloklar (varsayılan):** Blok, en az 16 konum dolduktan sonra gelen ilk boşlukta,
  `<eos>` / `<|end|>`'te ya da 24 konum dolunca kapanır; kalanı `<pad>` olur. Kural nedenseldir:
  yalnızca görülmüş tokenlere bakar. Ön eğitim dizileri 24.576 konumluk (1.024 blok) parçalara
  paketlenir.
- **Sabit bloklar:** Belge ya da mesaj sonu blok ortasına gelirse bloğun kalanı `<pad>` ile 16'nın
  katına tamamlanır. Ön eğitim dizileri 16.384 baytlık (1.024 blok) parçalara paketlenir.
- İki modda `<pad>` hedeflerinin kaybı maskelenir; her belge ve mesaj yeni bir blokla başlar.
  Ayrıntılar: [tokenizer.md](tokenizer.md#blok-hizalaması).

## Kayıp ve başlatma

```
loss = cross_entropy(logits, targets, ignore_index=PAD)
     + z_loss_weight * mean(logsumexp(logits)^2)
     + mtp_weight * mtp_cross_entropy
```

- Kayıp, `z_loss` (`1e-4`) ve RMSNorm fp32'de hesaplanır; loglanan kayıp ve BPB saf cross-entropy'dir.
- MTP terimi varsayılan olarak yoktur (`mtp_depth = 0`). Global model zaten her blokta sonraki
  bloğun baytlarını (kelime sınırlı blokta ~20, sabit blokta 16) öngördüğü için MTP'nin katkısı
  belirsiz, maliyeti ise eğitim hesabının ~%10'u (150M; 20M'de ~%14; sabit bloklarda ~%8,5 / ~%13).
  Kodu duruyor: `mtp_depth = 1` ve `mtp_weight = 0.1` ile açılır.
- Optimizatör: ön eğitimde hibrit **Muon + AdamW** (`optimizer = "muon"`, 2B gizli matrislerde 5
  adımlık Newton-Schulz ortogonalizasyonu, diğer parametrelerde AdamW); SFT'de **AdamW** (veya
  `--optimizer adamw|muon`). Hız için birleştirilmiş matrislerin (QKV, SwiGLU gate/up, decoder'ın
  konuma özel yuvaları) her parçası Muon'da ayrı bir katman gibi ortogonalleştirilir.
- Ağırlıklar: normal dağılım, std 0,02. Artık dallarının çıkış projeksiyonları: std 0,02 / √(2 × katman).
- RMSNorm ağırlıkları 1; başlangıç vektörü std 0,02.

### Paketli dizilerde belge yalıtımı

Ön eğitimde 24.576 konumluk (sabit modda 16.384 baytlık) bir dizide birkaç belge, paketli
SFT'de birkaç konuşma arka arkaya durur. Her belge `<bos>`, her konuşma `<|system|>` ile bir blok
sınırında başlar ve eğitimde tek başına işlenmiş gibi hesaplanır; yani üretimdeki temiz
başlangıçla aynıdır:

- Global transformer varsayılan olarak belge içi dikkat maskesi kullanır. Deneysel
  `variable_attention` her belgeye ayrı nedensel dikkat uygular.
- Encoder ve decoder konvolüsyonları: yeni belgenin ilk `kernel − 1` konumu önceki belgeyi okumaz
  (`layers.Boundaries`). Bu konumlar sıfır sol dolguyla yeniden hesaplanır. Böylece düşük
  hassasiyette önceki belgenin etkisi çıkarma işlemindeki yuvarlamadan dolayı kalmaz.
- Decoder'da belgenin ilk bloğu, birimi ve baytı önceki belgenin çıktıları yerine `block_start`,
  `unit_start` ve `byte_start` vektörlerini alır. MTP başlığı da aynı sınırları kullanır.
- Tek istisna sınır konumunun kendisidir: hedefi (`<bos>` / `<|system|>`) hiçbir kayıpta öğrenilmez.
- Koşul: konvolüsyonlar bir bloktan geriye uzanmaz (`byte_kernel − 1 ≤ blok boyutu`,
  `unit_kernel − 1 ≤ units_per_block`; kelime sınırlı blokta 24 / 6, sabit blokta 16 / 4);
  `MozaikConfig` bunu denetler.

Testler `tests/model/test_packing.py`'dedir: paketli dizideki her belge, tek başına çalıştırılan
belgeyle aynı logit'leri verir.

## Üretim

Global transformer'a KV önbelleği, konvolüsyonlara durum önbelleği tutulur. Ayrıntılar ve
optimizasyonlar: [cikarim.md](../kullanim/cikarim.md).

```
1. İstemi baytlara çevir ve modelin blok düzenine diz (kelime sınırlı blokta boşluklardan sonra
   dolgu eklenir). Tam blokları encoder → global'den geçir.
2. Son tam bloğun çıktısı = mevcut bloğun özeti.
3. Decoder 2 ile mevcut birimin bağlamını hesapla.
4. Decoder 1 ile birimin baytlarını tek tek üret. <eos> ya da <|end|> gelirse dur.
5. Üretilen bayt bloğu kapatıyorsa (kelime sınırlı blokta 16. konumdan sonra bir boşluk) yuvanın
   kalanını <pad> ile doldur; dolgular örneklenmez, kendiliğinden beslenir.
6. Birim dolunca encoder'dan geçir; blok dolunca (6 birim, sabit modda 4) global'i 1 adım ilerlet.
```

| Parça | Ne sıklıkla çalışır? |
|---|---|
| Global transformer | Blokta bir (kelime sınırlı: ortalama ~20 baytta; sabit: 16 baytta bir) |
| Decoder 2 | 4 konumda bir |
| Decoder 1 | Her konumda (dolgu konumları yalnızca beslenir) |

Sabit modda yarım blok ya da birim için `<pad>` gerekmez; decoder zaten bayt bayt çalışır. Kelime
sınırlı modda üretici, eğitimdeki düzenle birebir aynı dolguları ekler. Sohbette istem `<|end|>`
ve blok sınırıyla biter, asistan yanıtı yeni bir blokla başlar.

## Pilot (Mozaik-20M)

Ayrıntılar: [pilot.md](../egitim/pilot.md). Pilot, ana modelle **aynı mimariyi** (bayt + kelime
sınırlı bloklar) küçük ölçekte dener; başka modellerle karşılaştırma yapılmaz. Tek karşılaştırma iki
blok modu arasındadır: kelime sınırlı pilot (`pilot.toml`) ve sabit 16 baytlık bloklu pilot
(`pilot-fixed.toml`). Amaç:

- Kodun, veri hattının ve nedenselliğin doğru çalıştığını göstermek.
- Kaybın ve BPB'nin düzgün düştüğünü, ara örnek çıktıların anlamlılaştığını görmek.
- Bellek, hız ve hiperparametreleri (öğrenme oranı, batch) 150M'den önce ayarlamak.

Ana ölçüt **bayt başına bit (BPB)**, dil ve kaynak bazında.

## Modül yapısı

```
src/mozaik/model/
├── config.py         # MozaikConfig (dataclass); hazır ayarlar: mozaik-150m, mozaik-20m, mozaik-tiny (testler)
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
├── test_causality.py      # gelecek değişince geçmiş logit'ler aynı kalmalı (iki blok modunda)
├── test_packing.py        # paketli dizide belge yalıtımı (iki blok modunda)
└── test_params.py         # parametre sayısı bu belgedeki tabloyla uyumlu (iki blok modunda)
```
