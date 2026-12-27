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
| 256 | `<pad>` | Blok doldurma; kaybı maskelenir |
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

Model 16 baytlık bloklarla çalışır. Ön eğitimde bir belge şöyle dizilir:

```
<bos> baytlar <eos> <pad>...   (16'nın katına tamamlanır)
```

Kayıp `<pad>` ve `<bos>` hedeflerinde hesaplanmaz (`<bos>` önceden tahmin edilemez); `<eos>` öğrenilir.

- Belge sonu (`<eos>`) ya da mesaj sonu (`<|end|>`) blok ortasına gelirse bloğun kalanı
  `<pad>` ile 16'nın katına tamamlanır. `<pad>` hedeflerinin kaybı maskelenir.
- Her belge ve her sohbet mesajı yeni bir blokla başlar. Ortalama kayıp: belge başına ~7,5 bayt.
- Çok baytlı bir karakterin blok sınırında bölünmesi sorun değildir: encoder komşu bloğu görür,
  decoder baytları sırayla üretir.

## Sohbet şablonu

```
<|system|>Sen Mozaik'sin ...<|end|>
<|user|>Merhaba!<|end|>
<|assistant|>Merhaba, nasıl yardımcı olabilirim?<|end|>
```

- Her `<|end|>` tokeninden sonra blok `<pad>` ile 16'nın katına tamamlanır. Böylece asistan
  yanıtı her zaman yeni bir blokla başlar.
- SFT'de kayıp yalnızca asistan mesajlarının baytlarında (ve onların `<|end|>`'unda) hesaplanır.

## Saklama

Veri hattı ham baytları `uint8` dosyalarına, belge sınırlarını ayrı bir `uint64` dizin dosyasına
yazar. `<eos>` ve `<pad>` tokenleri veri yükleyicide eklenir; böylece disk kullanımı metin boyutu
kadardır. Modele giren diziler `uint16`'dır.

## Modül yapısı

```
src/mozaik/tokenizer/
├── constants.py        # özel token id'leri, sözlük boyutu (272), blok boyutu (16)
├── byte_codec.py       # encode, decode, render (özel tokenleri adıyla gösterir)
├── layout.py           # blok hizalaması, belge düzeni, ön eğitim kayıp maskesi
└── chat_template.py    # sohbet şablonu, mesaj hizalaması, kayıp maskesi, varsayılan sistem mesajı
```

## Testler

```
tests/tokenizer/
├── test_byte_codec.py     # kayıpsızlık: Türkçe, İngilizce, emoji, kod, rastgele Unicode
├── test_layout.py         # belge düzeni, blok hizalaması, kayıp maskesi
└── test_chat_template.py  # şablon, 16'nın katına hizalama, maske yalnızca asistan mesajlarında
```
