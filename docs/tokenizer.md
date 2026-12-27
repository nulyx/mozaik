# Hece Tokenizer Tasarımı

## İlkeler

1. **Kayıpsız:** Her girdi için `decode(encode(metin)) == metin`. Hiçbir bilgi atılmaz.
2. **Bilinmeyen token yok:** Sözlükte olmayan hece harflere, sözlükte olmayan karakter
   UTF-8 baytlarına bölünür. "En benzer heceye çevirme" yoktur.
3. **Kural tabanlı ve belirlenimci:** Heceleme öğrenilmez; Türkçe kurallarla yapılır.
   Öğrenilen tek şey, hangi hecelerin sözlüğe gireceği (sıklık).
4. **Normalleştirme yok:** Tokenizer metni değiştirmez. Unicode NFC ve boşluk temizliği
   veri hattında (`seslem.data`) yapılır.

## Akış

```
metin
  → ön bölme         kelime / rakam / boşluk / noktalama / diğer
  → büyük harf       kelimeyi küçült, ⟨B⟩ / ⟨BB⟩ işareti ekle
  → heceleme         küçük harfli kelimeyi hecelere ayır
  → sözlük eşleme    hece → token; yoksa harfler; harf yoksa baytlar
  → token id'leri    uint16
```

Örnek:

```
"Bugün Ankara'da 2026."
→ ⟨B⟩ bu · gün · ⟨B⟩ ▁an · ka · ra · ' · da · ▁ · 2 · 0 · 2 · 6 · .
```

## 1. Ön bölme

Metin, düzenli ifadeyle şu parçalara ayrılır:

| Parça | Tanım | Örnek |
|---|---|---|
| Kelime | Ardışık harfler (Türkçe + İngilizce + â î û) | `Ankara`, `iPhone` |
| Rakam | Tek bir rakam | `2`, `0` |
| Boşluk | Boşluk, satır sonu, sekme | ` `, `\n` |
| Noktalama | Tek bir noktalama ya da sembol | `.`, `'`, `“` |
| Diğer | Kalan her şey (emoji, başka alfabeler) | `😀`, `é`, `Ж` |

- Kesme işareti kelimeyi böler: `Ankara'da` → `Ankara` · `'` · `da`.
- Harf kümesi: `a b c ç d e f g ğ h ı i j k l m n o ö p q r s ş t u ü v w x y z â î û`
  ve büyük hâlleri. Bu kümenin dışında bir harf içeren kelime (`café`) hecelenmez,
  tamamı harf ve bayt yedeğine düşer.

## 2. Boşluk: önek işareti (▁)

Kelimeden önceki **tek boşluk**, kelimenin ilk tokenine `▁` öneki olarak eklenir:
`"bugün hava"` → `bu · gün · ▁ha · va`.

- İlk hece `▁` ile sözlükte yoksa, ayrı bir `▁` tokeni ve ardından hece ya da harfler gelir.
- Fazladan boşluklar ayrı `▁` tokenleridir. `\n` ve `\t` kendi tokenleridir.
- **Neden önek?** Ayrı bir boşluk tokeni kelime başına ~1 token ekler (~%30 daha uzun dizi).
  Önekle kelime sınırı bilgisi de hecenin içinde kalır.
- **Bedeli:** Aynı hecenin `▁gü` ve `gü` olmak üzere iki sürümü sözlükte yer kaplar.
- Ayrı boşluk tokeni alternatif olarak pilotta denenecek (`bosluk_modu="ayri"`).

## 3. Büyük harf

Sözlükte yalnızca küçük harfli heceler bulunur. Büyük harf bilgisi işaret tokeniyle taşınır:

| Kelime türü | Örnek | Kodlama |
|---|---|---|
| Küçük | `ankara` | `▁an · ka · ra` |
| İlk harf büyük | `Ankara` | `⟨B⟩ ▁an · ka · ra` |
| Tamamı büyük (2+ harf) | `TBMM` | `⟨BB⟩ ▁ · t · b · m · m` |
| Karışık | `iPhone` | Hecelenmez; harf harf, büyük harfler kendi tokenleriyle: `▁ · i · P · h · o · n · e` |

**Türkçe küçük/büyük harf dönüşümü:** Python'un `str.lower()` fonksiyonu Türkçede yanlıştır
(`"I".lower()` → `"i"`, `"İ".lower()` → `"i̇"`). Bu yüzden özel fonksiyonlar kullanılır:

- `tr_kucuk`: `I` → `ı`, `İ` → `i`, kalanı `lower()`
- `tr_buyuk`: `i` → `İ`, `ı` → `I`, kalanı `upper()`

**Doğrulamalı kodlama:** Kodlayıcı bir kelimeye `⟨B⟩` ya da `⟨BB⟩` vermeden önce, geri
çözünce aynı kelimenin çıktığını kontrol eder. Çıkmıyorsa (ör. İngilizce `Istanbul` yazımı
belirsizse) kelime karışık türe düşer ve harf harf kodlanır. Böylece kayıpsızlık her durumda
korunur.

## 4. Heceleme

Küçük harfe çevrilmiş kelimeye uygulanır. Ünlüler: `a e ı i o ö u ü â î û`.

1. Ünlülerin yerini bul. Her hecede tam bir ünlü vardır.
2. İki ünlü arasındaki ünsüz sayısına göre hece sınırı:

| Aradaki ünsüz | Sınır | Örnek |
|---|---|---|
| 0 | İki ünlünün arası | `sa-at`, `şi-ir` |
| 1 | Ünsüzden önce | `a-raş`, `bu-gün` |
| 2 veya daha fazla | Son ünsüzden önce | `türk-çe`, `kont-rol`, `e-lekt-rik` |

3. Kelime başındaki ünsüzler ilk heceye, sondakiler son heceye eklenir: `stra-te-ji`, `tren`.
4. Ünlüsü olmayan kelimeler (`km`, `tl`) hecelenmez, tek parça kalır. Sözlükte yoksa harflere bölünür.

Doğrulanmış örnekler:

| Kelime | Heceler |
|---|---|
| evlerimizden | ev-le-ri-miz-den |
| gelemeyeceğim | ge-le-me-ye-ce-ğim |
| üniversitede | ü-ni-ver-si-te-de |
| kitapçılık | ki-tap-çı-lık |
| psikoloji | psi-ko-lo-ji |

## 5. Sözlük

### Token düzeni

| ID aralığı | İçerik | Sayı |
|---|---|---:|
| 0–11 | Özel tokenler (aşağıda) | 12 |
| 12–31 | Ayrılmış (ileride kullanım için) | 20 |
| 32–287 | Baytlar `<0x00>`–`<0xFF>` | 256 |
| 288–297 | Rakamlar `0`–`9` | 10 |
| 298–367 | Harfler (35 küçük + 35 büyük) | 70 |
| 368–~410 | Noktalama ve semboller | ~40 |
| ~410– | Heceler (`▁`'lı ve `▁`'sız), sıklığa göre | kalan |

### Özel tokenler

| ID | Token | Görev |
|---:|---|---|
| 0 | `<pad>` | Blok doldurma; kaybı maskelenir |
| 1 | `<bos>` | Belge başı |
| 2 | `<eos>` | Belge sonu |
| 3 | `⟨B⟩` | Sonraki kelimenin ilk harfi büyük |
| 4 | `⟨BB⟩` | Sonraki kelimenin tamamı büyük |
| 5 | `▁` | Tek başına boşluk |
| 6 | `\n` | Satır sonu |
| 7 | `\t` | Sekme |
| 8 | `<\|sistem\|>` | Sohbet: sistem mesajı |
| 9 | `<\|kullanici\|>` | Sohbet: kullanıcı mesajı |
| 10 | `<\|asistan\|>` | Sohbet: asistan mesajı |
| 11 | `<\|son\|>` | Sohbet: mesaj sonu |

### Sözlük boyutu

Sabit kısım ~410 token tutar, kalan yer hecelere gider:

| Sözlük | Hece yeri | Değerlendirme |
|---:|---:|---|
| 1.024 | ~610 | Az; `▁`'lı ve `▁`'sız sürümlerle hece başına ~300 hece kalır. Yedek oranı yüksek olur. |
| 2.048 | ~1.640 | Pilotta denenecek. |
| 4.096 | ~3.690 | Varsayılan. |

Türkçede ~8.000 farklı hece var, ama dağılım çok dengesiz; en sık birkaç bin hece metnin
çok büyük kısmını kapsar.

### Sözlüğü oluşturma

1. Eğitim karışımından temsilî ~1 GB örnek al (İngilizce payı dahil).
2. Ön bölme, büyük harf ve heceleme uygula; her hece birimini (`▁gü`, `gü`) say.
3. En sık `N` birimi sözlüğe al (`N = sözlük boyutu − sabit kısım`).
4. **Kapsama raporu** üret: hece tokeni / harf yedeği / bayt yedeği oranları.
   Hedef: yedeğe düşen token oranı **%5'in altında**.
5. Sözlüğü JSON olarak kaydet:

```json
{
  "surum": 1,
  "bosluk_modu": "onek",
  "boyut": 4096,
  "tokenler": ["<pad>", "<bos>", "..."]
}
```

## 6. Kodlama ve çözme

**Kodlama (kelime başına):**

1. Büyük harf türünü belirle, kelimeyi `tr_kucuk` ile küçült, gerekirse işaret ekle.
2. Hecele. Her hece için sırayla dene: `▁`'lı hece (ilk hecede, öncesinde boşluk varsa)
   → hece → harfler → baytlar.
3. Sonucu önbelleğe al. Aynı kelime metinde binlerce kez geçtiği için önbellek işi
   büyük ölçüde hızlandırır.

**Çözme:** Tokenleri sırayla birleştir:

- `▁` → boşluk
- `⟨B⟩` / `⟨BB⟩` → sonraki kelimeye `tr_buyuk` uygula
- Ardışık bayt tokenlerini topla ve UTF-8 olarak çöz

Üretim sırasında model geçersiz bir bayt dizisi üretirse `errors="replace"` kullanılır.
Eğitim verisinin geri çözümünde bu durum oluşmaz.

## Sohbet şablonu

```
<|sistem|> Sen Seslem'sin ... <|son|>
<|kullanici|> Merhaba! <|son|>
<|asistan|> Merhaba, nasıl yardımcı olabilirim? <|son|>
```

- Her `<|son|>` tokeninden sonra blok `<pad>` ile 8'in katına tamamlanır. Böylece her mesaj
  yeni bir blokla başlar (bkz. [mimari.md](mimari.md#blok-hizalaması)).
- SFT'de kayıp yalnızca asistan mesajlarının tokenlerinde (ve onların `<|son|>`'unda) hesaplanır.

## Modül yapısı

```
src/seslem/tokenizer/
├── sabitler.py     # özel tokenler, harf ve ünlü kümeleri, noktalama listesi
├── harf.py         # tr_kucuk, tr_buyuk, büyük harf türü
├── on_bolme.py     # düzenli ifadeyle parçalara ayırma
├── heceleme.py     # hecele(kelime) -> list[str]
├── sozluk.py       # Sozluk: oluştur, kaydet, yükle, kapsama raporu
└── tokenizer.py    # SeslemTokenizer: encode, decode, encode_batch
```

## Testler

```
tests/tokenizer/
├── test_harf.py        # İ/ı dönüşümleri, büyük harf türleri
├── test_heceleme.py    # yukarıdaki doğrulanmış örnekler ve kenar durumlar
└── test_tokenizer.py   # kayıpsızlık: Türkçe, İngilizce, emoji, kod, çoklu boşluk, \r\n
```

Kayıpsızlık testi, rastgele üretilmiş Unicode metinler üzerinde de çalıştırılmalıdır.

## Performans hedefi

- 50 GB metni Colab CPU'sunda birkaç saatte tokenize etmek (önbellek + çoklu süreç).
- Çıktı `uint16` (sözlük 65.536'dan küçük), `np.memmap` ile okunacak `.bin` dosyaları.
