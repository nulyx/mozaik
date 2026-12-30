# Bayt Girdisi

Mozaik bir tokenizer kullanmaz: metin doğrudan **UTF-8 baytları** olarak modele girer. Anlamlı
birimleri (harf, hece, kelime parçası) modelin iki aşamalı CNN encoder'ı kendisi öğrenir
(bkz. [mimari.md](mimari.md)).

## Neden bayt?

- **Tokenizer yok:** Heceleme, dil seçimi, sözlük, kapsama raporu ve yedek mekanizması gerekmez.
- **Kayıpsız ve evrensel:** Türkçe, İngilizce, emoji, kod; her metin baytlarla temsil edilir.
  Bilinmeyen token kavramı yoktur.
- **İki dile eşit:** Türkçe ve İngilizce aynı şekilde işlenir.


## Sözlük (272 token)

| ID | Token | Görev |
|---:|---|---|
| 0–255 | `<0x00>`–`<0xFF>` | UTF-8 baytları |
| 256 | `<pad>` | Blok doldurma (kelime sınırlı blokta boşluktan sonra; iki modda belge ve mesaj sonunda); kaybı maskelenir |
| 257 | `<bos>` | Belge başı |
| 258 | `<eos>` | Belge sonu |
| 259 | `<\|system\|>` | Sohbet: sistem mesajı |
| 260 | `<\|user\|>` | Sohbet: kullanıcı mesajı |
| 261 | `<\|assistant\|>` | Sohbet: asistan mesajı |
| 262 | `<\|end\|>` | Sohbet: mesaj sonu |
| 263–271 | Ayrılmış | İleride kullanım için |

## Kodlama ve çözme

```python
def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def decode(ids: list[int]) -> str:
    return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")
```

- **Normalleştirme yok:** Unicode NFC ve boşluk temizliği veri hattında (`mozaik.data`) yapılır.
- **Kayıpsızlık:** Geçerli her metin için `decode(encode(metin)) == metin`.
- Model üretim sırasında geçersiz bir bayt dizisi üretirse `errors="replace"` kullanılır.

### Bayt sayıları

| Karakter | Bayt |
|---|---:|
| ASCII (İngilizce harfler, rakamlar, temel noktalama) | 1 |
| Türkçeye özgü harfler (`ç ğ ı ö ş ü İ â î û`) | 2 |
| Çoğu sembol (`€`, `“`), Çince, Japonca | 3 |
| Emoji | 4 |

Ortalama: Türkçe kelime ~6,8 bayt, İngilizce kelime ~6 bayt (boşluk dahil).

## Blok hizalaması

Model bloklarla çalışır. Blok düzeni `block_mode` ayarıyla seçilir; iki modu da
`mozaik.tokenizer.BlockLayout` uygular (`layout.py`).

<p align="center">
<img src="../assets/bayt-girdisi.svg" alt="Bugün hava çok güzel: kelime sınırlı blokta boşluk bloğu kapatır, kalan yuva dolguyla tamamlanır ve sonraki kelime yeni bloğun başında açılır; sabit 16 baytlık blokta çok kelimesi iki bloğa bölünür" width="100%">
</p>

### Kelime sınırlı bloklar (varsayılan, `block_mode = "word"`)

Blok **24 konumluk bir yuvadır** (6 birim × 4 bayt). Blok içi `p`. konumdaki tokenden sonra blok
kapanır, eğer:

- token bir boşluktur (boşluk, sekme, `\n`, `\r`) ve `p + 1 ≥ 16` (`word_min_fill`), ya da
- token `<eos>` ya da `<|end|>`'tur, ya da
- yuva dolmuştur (24 konum).

Yuvanın kalanı `<pad>` olur; sonraki kelime yeni bloğun başında açılır.

```
<bos>Bugün hava çok␣ <pad>×6     (18 bayt + 6 dolgu = 24 konum)
güzel.<eos> <pad>×16             (belge sonu: yuvanın kalanı dolgu)
```

- **Nedensel:** Kapanma kararı yalnızca o ana kadar görülmüş tokenlere bakar (boşluk üretildikten
  sonra blok kapanır). Üretimde dolgular `Generator` tarafından kendiliğinden eklenir, örneklenmez.
- **Maliyet:** Gerçek metinde blok başına ortalama ~20 bayt düşer; metin baytı başına ~1,2 konum
  (proje belgelerinde ölçülen 1,20; kısa kelimeli metinde daha fazla). Eğitim betikleri bu oranı
  eğitim verisinden ölçer (`measure_expansion`).
- **Bağlam:** 24.576 konum = 6.144 birim = 1.024 blok ≈ 20.500 metin baytı.
- Uzun kelimeler (24 baytı aşan URL, kod) yuva dolunca bölünür; sonraki blok kelimenin ortasından
  devam eder.

### Sabit bloklar (`block_mode = "fixed"`)

Blok her zaman **16 bayttır** (4 birim). Yalnızca `<eos>` ve `<|end|>` bloğu erken kapatır:

```
<bos> baytlar <eos> <pad>...   (16'nın katına tamamlanır)
```

Bağlam 16.384 bayt = 4.096 birim = 1.024 blok. Kelimeler blok ortasında bölünebilir (yukarıdaki
diyagramda "çok"). `v0.8.35` öncesinde kaydedilmiş checkpoint'ler bu modla yüklenir.

### İki modda ortak

Kayıp `<pad>` ve `<bos>` hedeflerinde hesaplanmaz (`<bos>` önceden tahmin edilemez); `<eos>` öğrenilir.

- Belge sonu (`<eos>`) ya da mesaj sonu (`<|end|>`) blok ortasına gelirse bloğun kalanı `<pad>`
  olur. `<pad>` hedeflerinin kaybı maskelenir.
- Her belge ve her sohbet mesajı yeni bir blokla başlar. Sabit modda ortalama kayıp belge başına
  ~7,5 konum; kelime sınırlı modda belge sonu yuvasının kalanı (~12 konum).
- Çok baytlı bir karakterin blok sınırında bölünmesi sorun değildir: encoder komşu bloğu görür,
  decoder baytları sırayla üretir.

## Sohbet şablonu

```
<|system|>Sen Mozaik'sin ...<|end|>
<|user|>Merhaba!<|end|>
<|assistant|>Merhaba, nasıl yardımcı olabilirim?<|end|>
```

- Her `<|end|>` tokeninden sonra bloğun kalanı `<pad>` olur (kelime sınırlı blokta 24, sabit
  modda 16 konumluk yuvanın kalanı). Böylece asistan yanıtı her zaman yeni bir blokla başlar.
- Mesaj içinde bloklar seçilen moda göre kapanır (kelime sınırlı blokta boşluklarda).
- Üretim istemi (`<|assistant|>`) açık bırakılır: bloğu, üretilen yanıt kapatır.
- SFT'de kayıp yalnızca asistan mesajlarının baytlarında (ve onların `<|end|>`'unda) hesaplanır.

## Saklama

Veri hattı ham baytları `uint8` dosyalarına, belge sınırlarını ayrı bir `uint64` dizin dosyasına
yazar. `<eos>` ve `<pad>` tokenleri veri yükleyicide eklenir; böylece disk kullanımı metin boyutu
kadardır. Modele giren diziler `uint16`'dır.

## Modül yapısı

```
src/mozaik/tokenizer/
├── constants.py        # özel token id'leri, sözlük boyutu (272), blok modları ve boyutları (24 / 16)
├── byte_codec.py       # encode, decode, render (özel tokenleri adıyla gösterir)
├── layout.py           # BlockLayout (kelime sınırlı / sabit bloklar), belge düzeni, kayıp maskesi
└── chat_template.py    # sohbet şablonu, mesaj hizalaması, kayıp maskesi, varsayılan sistem mesajı
```

## Testler

```
tests/tokenizer/
├── test_byte_codec.py     # kayıpsızlık: Türkçe, İngilizce, emoji, kod, rastgele Unicode
├── test_layout.py         # kelime sınırı kuralı, sabit bloklar, belge düzeni, kayıp maskesi
└── test_chat_template.py  # şablon, blok hizalaması (24 / 16), maske yalnızca asistan mesajlarında
```
