# Seslem Mimarisi

Seslem, Türkçe ve İngilizce heceler üzerinde çalışan **hiyerarşik** bir dil modelidir. Küçük yerel ağlar heceleri
işler, büyük global transformer ise 8 hecelik bloklar üzerinde çalışır.

```mermaid
flowchart LR
    T["Heceler<br/>(B, 8192)"] --> E["Hece gömmesi<br/>(B, 8192, 512)"]
    E --> ENC["Encoder<br/>causal CNN ×3"]
    ENC --> DS["8× küçültme<br/>(B, 1024, 1024)"]
    DS --> G["Global transformer<br/>24 katman"]
    G --> K["1 blok kaydır"]
    K --> DEC["Yerel decoder<br/>causal CNN ×4"]
    E -. "önceki hece" .-> DEC
    DEC --> L["Hece olasılıkları<br/>(B, 8192, 8192)"]
```

## Yapılandırmalar

| Ayar | Seslem-300M | Seslem-20M (pilot) |
|---|---:|---:|
| Sözlük (`V`) | 8.192 (iki dilli) | 8.192 (4.096 denenecek) |
| Blok boyutu (`blok`) | 8 | 8 (4 denenecek) |
| Bağlam (hece / blok) | 8.192 / 1.024 | 8.192 / 1.024 |
| Yerel boyut (`d_yerel`) | 512 | 256 |
| Global boyut (`d_global`) | 1.024 | 512 |
| Encoder katmanı | 3 | 2 |
| Global katman | 24 | 6 |
| Global head / KV head | 16 / 4 | 8 / 2 |
| Global MLP (SwiGLU) | 2.816 | 1.408 |
| Decoder katmanı | 4 | 2 |
| Yerel MLP (SwiGLU) | 1.536 | 768 |
| Konvolüsyon çekirdeği | 5 | 5 |

### Parametre sayıları

| Parça | Seslem-300M | Seslem-20M |
|---|---:|---:|
| Hece gömmesi | 4,19M | 2,10M |
| Encoder (katmanlar + küçültme) | 11,28M | 2,23M |
| Global transformer | 270,59M | 16,92M |
| Yerel decoder | 9,98M | 1,32M |
| Çıkış katmanı | gömmeyle paylaşımlı | gömmeyle paylaşımlı |
| **Toplam** | **296,04M** | **22,56M** |

### İşlem maliyeti

Global transformer 8 hecede bir çalıştığı için hece başına işlem, parametre sayısından çok düşüktür:

| | Seslem-300M | Seslem-20M |
|---|---:|---:|
| Hece başına çarpma-toplama | ~55M | ~6,7M |
| Ana eğitim (~6 milyar hece, parametre başına 20) | 2,0×10¹⁸ FLOP | — |
| Pilot (~120 milyon hece) | — | 4,8×10¹⁵ FLOP |

15 T4 ile (fp16, gerçekçi ~20 TFLOPS/kart) ana eğitim teorik olarak ~1,8 saat eder. Yerel katmanlar
küçük matrislerle çalıştığı ve makineler arası iletişim zaman aldığı için gerçekçi tahmin
**~2–3 saat**. Pilot birkaç T4'te dakikalar sürer. Donanım ve eğitim ayarları: [egitim.md](egitim.md).

Hiperparametreler değişirse bu tablolar güncellenmeli; `tests/model/test_parametre.py` uyumu denetler.

## Parçalar

Aşağıda `T` hece sayısı (8.192), `N = T / blok` blok sayısı (1.024).

### 1. Hece gömmesi

`E: (V, d_yerel)`. Çıkış katmanıyla paylaşılır.

```
x = E[token]                         # (B, T, d_yerel)
```

### 2. Encoder

Her katman ConvNeXt benzeri, ön normalizasyonlu iki alt bloktan oluşur:

```
x = x + DWConv_causal(RMSNorm(x))    # derinlemesine (depthwise) konvolüsyon, çekirdek 5
x = x + SwiGLU(RMSNorm(x))           # d_yerel → 1536 → d_yerel
```

- **Nedensel konvolüsyon:** Yalnızca sola 4 dolgu. Her pozisyon kendisini ve önceki 4 heceyi görür.
- **Derinlemesine konvolüsyon:** Kanal başına ayrı çekirdek; parametresi ve işlemi çok az.

**8× küçültme:** Her bloğun 8 hece vektörü uç uca eklenip tek bir doğrusal katmandan geçer
(çekirdeği ve adımı 8 olan bir konvolüsyonla aynı şey):

```
x = x.reshape(B, N, blok * d_yerel)  # (B, 1024, 4096)
b = RMSNorm(W_kucult @ x)            # (B, 1024, d_global)
```

### 3. Global transformer

Llama tarzı standart bir decoder:

- Ön normalizasyon (RMSNorm), bias yok
- RoPE (θ = 10.000), 1.024 blok pozisyonu
- GQA: 16 sorgu head'i, 4 KV head'i, head boyutu 64
- QK-norm: sorgu ve anahtarlar RMSNorm'dan geçer (yüksek öğrenme oranında kararlılık)
- SwiGLU MLP
- `F.scaled_dot_product_attention(is_causal=True)`: Ampere ve sonrasında FlashAttention; T4'te (Turing)
  otomatik olarak bellek dostu attention çekirdeği

```
h = GlobalTransformer(b)             # (B, N, d_global)
```

### 4. Bir blok kaydırma

Global transformer'ın blok `j` çıktısı, `j`. bloğa kadar olan her şeyi görmüştür. Bu yüzden
**blok `j+1`'in hecelerini tahmin etmek** için kullanılır. Çıktı bir blok sağa kaydırılır,
ilk bloğa öğrenilen bir başlangıç vektörü konur:

```
ozet = concat([s_baslangic], h[:, :-1])   # (B, N, d_global)
```

### 5. Yerel decoder

Blok `j`'nin `i`. hecesinin girdisi üç şeyin toplamıdır:

```
g[j, i] = E[önceki hece]             # bir adım kaydırılmış gerçek hece
        + W_ozet @ ozet[j]           # blok özeti (8 pozisyona aynı vektör)
        + P[i]                       # bloktaki konum, i ∈ 0..7
```

- "Önceki hece", `j*8 + i − 1` pozisyonundaki hecedir. `i = 0` için bu, önceki bloğun son hecesidir.
  Dizinin ilk pozisyonu için `<bos>` kullanılır.
- Öğrenilen bir upsample yoktur; blok özeti doğrudan eklenir (MegaByte benzeri).

Ardından encoder'la aynı yapıda 4 katman ve çıkış:

```
y = DecoderKatmanlari(g)             # 4 × (DWConv_causal + SwiGLU), çekirdek 5
logit = RMSNorm(y) @ E.T             # (B, T, V)
```

Konvolüsyonlar blok sınırında durmaz, tüm hece dizisi üzerinde kayar. 4 katman × çekirdek 5,
her heceye **son 17 heceyi** görme imkânı verir. Önceki bloğun sonunu görerek blok
sınırlarındaki kopukluğu kapatır.

## Nedensellik

Hiçbir bileşen tahmin edeceği heceyi görmez:

| Bileşen | Gördüğü |
|---|---|
| Encoder (blok `j`) | Blok `j` ve öncesindeki heceler |
| Global (blok `j` çıktısı) | Blok 0..`j` |
| Kaydırılmış özet (blok `j`) | Blok 0..`j−1` |
| Decoder (pozisyon `j*8+i`) | `j*8+i−1` ve öncesindeki heceler + blok 0..`j−1` özeti |

**Test:** Rastgele bir girdide `k` pozisyonundan sonraki heceleri değiştirmek, `k` ve öncesindeki
pozisyonların logit'lerini **hiç** değiştirmemelidir. Bu test her mimari değişikliğinde çalışır.

## Blok hizalaması

- Belge sonu (`<eos>`) ya da mesaj sonu (`<|son|>`) blok ortasına gelirse bloğun kalanı
  `<pad>` ile doldurulur. `<pad>` hedeflerinin kaybı maskelenir.
- Her belge ve her sohbet mesajı yeni bir blokla başlar.
- Ön eğitim dizileri 8.192 hecelik parçalara paketlenir; parça uzunluğu her zaman 8'in katıdır.
- Ortalama kayıp: belge başına ~3,5 `<pad>` hecesi.

## Kayıp

```
kayip = cross_entropy(logit, hedef, ignore_index=PAD)
```

SFT'de kullanıcı ve sistem mesajlarının hedefleri de maskelenir; yalnızca asistan mesajları öğrenilir.

## Başlatma

- Tüm ağırlıklar: normal dağılım, std 0,02
- Artık (residual) dallarının çıkış projeksiyonları: std 0,02 / √(2 × katman sayısı)
- RMSNorm ağırlıkları: 1
- Başlangıç vektörü `s_baslangic`: std 0,02

## Üretim

Global transformer'a KV önbelleği, decoder konvolüsyonlarına durum önbelleği
(katman başına son 4 aktivasyon) tutulur.

```
1. İstemi heceye çevir. Tam blokları encoder → global'den geçir (KV önbelleği dolar).
2. Son tam bloğun çıktısı = mevcut bloğun özeti.
3. Mevcut blokta bilinen heceler varsa (yarım blok), bunları decoder'a girdi olarak ver.
4. Decoder ile bloğun kalan hecelerini tek tek üret.
   <eos> ya da <|son|> gelirse dur.
5. Blok dolunca encoder'dan geçir, global transformer'ı 1 adım ilerlet, 2'ye dön.
```

- Büyük model **8 hecede bir** çalışır; küçük decoder her hecede.
- Yarım blok için `<pad>` gerekmez: decoder zaten hece hece çalışır.
- Sohbette istem her zaman `<|son|>` ve blok sınırıyla biter, yani asistan yanıtı yeni bir blokla başlar.

## Karşılaştırma modelleri (pilot)

Hiyerarşik yapının katkısını ölçmek için aynı tokenizer ve aynı veriyle iki standart transformer:

| Model | Ayar | Eşit olan |
|---|---|---|
| Temel-eşit-işlem | 4 katman, d=320 | Hece başına işlem (~6M) |
| Temel-eşit-param | 6 katman, d=512 | Parametre sayısı (~21M) |

Ana ölçüt: ayrılmış doğrulama kümesinde **bayt başına bit (BPB)**.

## Modül yapısı

```
src/seslem/model/
├── yapilandirma.py   # SeslemConfig (dataclass), 300M ve 20M hazır ayarlar
├── katmanlar.py      # RMSNorm, SwiGLU, DWConvCausal, RoPE, Attention
├── encoder.py        # HeceEncoder: gömme + katmanlar + 8× küçültme
├── global_model.py   # GlobalTransformer
├── decoder.py        # YerelDecoder
├── seslem.py         # SeslemModel: forward, kayıp
└── uretim.py         # önbellekli üretim
```

```
tests/model/
├── test_sekiller.py      # her parçanın tensör şekilleri
├── test_nedensellik.py   # gelecek değişince geçmiş logit'ler aynı kalmalı
├── test_parametre.py     # parametre sayısı bu belgedeki tabloyla uyumlu
└── test_uretim.py        # önbellekli üretim = önbelleksiz forward
```
