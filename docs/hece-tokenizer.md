# İki Dilli Hece Tokenizer Tasarımı (karşılaştırma modeli)

> **Not:** Mozaik'in ana girdisi artık UTF-8 baytlarıdır ([tokenizer.md](tokenizer.md)). Bu belge,
> pilotta karşılaştırma için eğitilecek hece tabanlı modelin tasarımı olarak korunur. Aşağıdaki
> "Seslem" adları önceki proje adını gösterir.

Seslem'in tokenizer'ı Türkçe ve İngilizce metni hecelere böler. Türkçede kural tabanlı
heceleme, İngilizcede heceleme kalıpları (hyphenation patterns) kullanılır.

## İlkeler

1. **Kayıpsız:** Her girdi için `decode(encode(metin)) == metin`. Hiçbir bilgi atılmaz.
2. **Bilinmeyen token yok:** Sözlükte olmayan hece harflere, sözlükte olmayan karakter
   UTF-8 baytlarına bölünür. "En benzer heceye çevirme" yoktur.
3. **Kural tabanlı ve belirlenimci:** Heceleme öğrenilmez. Öğrenilen tek şey, hangi hecelerin
   sözlüğe gireceği (sıklık). Aynı metin her zaman aynı tokenlere dönüşür.
4. **Dil kelime düzeyinde seçilir:** Belge ya da istem dili verilmez; tokenizer her kelimenin
   dilini kendisi belirler. Böylece eğitimde ve sohbette aynı davranır.
5. **Normalleştirme yok:** Tokenizer metni değiştirmez. Unicode NFC ve boşluk temizliği
   veri hattında (`seslem.data`) yapılır.

## Akış

```
metin
  → ön bölme         kelime / rakam / boşluk / noktalama / diğer
  → dil seçimi       kelime Türkçe mi İngilizce mi?
  → büyük harf       dilin kuralıyla küçült, dile özel işaret ekle
  → heceleme         TR: kural tabanlı · EN: heceleme kalıpları
  → sözlük eşleme    hece → token; yoksa harfler; harf yoksa baytlar
  → token id'leri    uint16
```

Örnekler:

```
"Bugün Ankara'da 2026."
→ ⟨B⟩ bu · gün · ⟨B⟩ ▁an · ka · ra · ' · da · ▁ · 2 · 0 · 2 · 6 · .

"It is a beautiful day"
→ ⟨B:en⟩ it · ▁is · ▁a · ▁beau · ti · ful · ▁day
```

## 1. Ön bölme

| Parça | Tanım | Örnek |
|---|---|---|
| Kelime | Ardışık harfler (Türkçe + İngilizce + â î û) | `Ankara`, `beautiful`, `iPhone` |
| Rakam | Tek bir rakam | `2`, `0` |
| Boşluk | Boşluk, satır sonu, sekme | ` `, `\n` |
| Noktalama | Tek bir noktalama ya da sembol | `.`, `'`, `“` |
| Diğer | Kalan her şey (emoji, başka alfabeler) | `😀`, `é`, `Ж` |

- Kesme işareti kelimeyi böler: `Ankara'da` → `Ankara` · `'` · `da`; `don't` → `don` · `'` · `t`.
- Harf kümesi: `a b c ç d e f g ğ h ı i j k l m n o ö p q r s ş t u ü v w x y z â î û`
  ve büyük hâlleri. Bu kümenin dışında bir harf içeren kelime (`café`) hecelenmez,
  tamamı harf ve bayt yedeğine düşer.

## 2. Dil seçimi

Her kelime için sırayla:

1. **Türkçeye özgü harf** (`ç ğ ı ö ş ü İ â î û`) içeriyorsa → **Türkçe**.
2. **Sıklık tabloları:** Eğitim verisinden çıkarılan Türkçe ve İngilizce kelime sıklıkları
   (her dilde en sık ~200 bin kelime) karşılaştırılır. Kelime hangi dilde göreli olarak daha
   sıksa o dil seçilir.
3. **Hiçbir tabloda yoksa:** Bir önceki kelimenin dili kullanılır. Metnin başında Türkçe.

Örnekler: `kalem` → TR (yalnızca Türkçe tabloda), `table` → EN, `bir` → TR,
`her` (iki dilde de var) → göreli sıklığa göre, `GitHub` → tablolarda yoksa önceki kelimenin dili.

Tablolar tokenizer dosyasının içinde saklanır; aynı metin her zaman aynı şekilde kodlanır.
Yanlış dil seçimi bilgi kaybına yol açmaz, yalnızca kelime biraz daha fazla tokene bölünür.

## 3. Boşluk: önek işareti (▁)

Kelimeden önceki **tek boşluk**, kelimenin ilk tokenine `▁` öneki olarak eklenir:
`"bugün hava"` → `bu · gün · ▁ha · va`.

- İlk hece `▁` ile sözlükte yoksa, ayrı bir `▁` tokeni ve ardından hece ya da harfler gelir.
- Fazladan boşluklar ayrı `▁` tokenleridir. `\n` ve `\t` kendi tokenleridir.
- **Neden önek?** Ayrı bir boşluk tokeni kelime başına ~1 token ekler (Türkçede ~%30, İngilizcede
  ~%55 daha uzun dizi). Önekle kelime sınırı bilgisi de hecenin içinde kalır.
- Ayrı boşluk tokeni alternatif olarak pilotta denenecek (`bosluk_modu="ayri"`).

## 4. Büyük harf

Sözlükte yalnızca küçük harfli heceler bulunur. Büyük harf bilgisi **dile özel** işaret
tokeniyle taşınır:

| Kelime türü | Türkçe | İngilizce |
|---|---|---|
| Küçük | `ankara` → `▁an · ka · ra` | `day` → `▁day` |
| İlk harf büyük | `Ankara` → `⟨B⟩ ▁an · ka · ra` | `It` → `⟨B:en⟩ it` |
| Tamamı büyük (2+ harf) | `TBMM` → `⟨BB⟩ ▁ · t · b · m · m` | `NASA` → `⟨BB:en⟩ ▁nasa` (sözlükte yoksa harfler) |
| Karışık | `iPhone` → hecelenmez, harf harf: `▁ · i · P · h · o · n · e` | aynı |

**Neden dile özel işaret?** `i` harfinin büyüğü Türkçede `İ`, İngilizcede `I`. Tek bir işaret
olsaydı çözücü `⟨B⟩ it` dizisini `İt` mi `It` mi yapacağını bilemezdi.

| İşaret | Küçültme | Büyütme |
|---|---|---|
| `⟨B⟩`, `⟨BB⟩` (Türkçe) | `tr_kucuk`: `I` → `ı`, `İ` → `i`, kalanı `lower()` | `tr_buyuk`: `i` → `İ`, `ı` → `I`, kalanı `upper()` |
| `⟨B:en⟩`, `⟨BB:en⟩` (İngilizce) | `lower()` | `upper()` |

Python'un `str.lower()` fonksiyonu Türkçede yanlıştır (`"İ".lower()` → `"i̇"`), bu yüzden
Türkçe için özel fonksiyonlar kullanılır.

**Doğrulamalı kodlama:** Kodlayıcı bir kelimeye büyük harf işareti vermeden önce, geri
çözünce aynı kelimenin çıktığını kontrol eder. Çıkmıyorsa kelime karışık türe düşer ve harf
harf kodlanır. Böylece kayıpsızlık her durumda korunur.

## 5. Heceleme

### Türkçe: kural tabanlı

Ünlüler: `a e ı i o ö u ü â î û`.

1. Ünlülerin yerini bul. Her hecede tam bir ünlü vardır.
2. İki ünlü arasındaki ünsüz sayısına göre hece sınırı:

| Aradaki ünsüz | Sınır | Örnek |
|---|---|---|
| 0 | İki ünlünün arası | `sa-at`, `şi-ir` |
| 1 | Ünsüzden önce | `a-raş`, `bu-gün` |
| 2 veya daha fazla | Son ünsüzden önce | `türk-çe`, `kont-rol`, `e-lekt-rik` |

3. Kelime başındaki ünsüzler ilk heceye, sondakiler son heceye eklenir: `stra-te-ji`, `tren`.
4. Ünlüsü olmayan kelimeler (`km`, `tl`) tek parça kalır. Sözlükte yoksa harflere bölünür.

Doğrulanmış örnekler (TDK hecelemesiyle aynı):

| Kelime | Heceler |
|---|---|
| evlerimizden | ev-le-ri-miz-den |
| gelemeyeceğim | ge-le-me-ye-ce-ğim |
| üniversitede | ü-ni-ver-si-te-de |
| kitapçılık | ki-tap-çı-lık |
| psikoloji | psi-ko-lo-ji |

### İngilizce: heceleme kalıpları

İngilizce heceleme kurallı değildir; bu yüzden LibreOffice'in de kullandığı Liang heceleme
kalıpları (`pyphen` kütüphanesi, `en_US` sözlüğü) kullanılır.

- Kelime kenarlarında en az 1 harf bırakılır (`left=1, right=1`), böylece heceleme noktaları
  gerçek hecelere yaklaşır. pyphen 0.19 ile denendi: `beau-ti-ful`, `hel-lo`, `in-for-ma-tion`,
  `com-put-er`, `un-der-stand-ing`, `ta-ble`; kısa kelimeler (`it`, `day`, `world`) bölünmez.
- Kalıpların bölmediği kelimeler tek parça kalır; sözlükte yoksa harflere bölünür.
- `pyphen` lisansı: GPL-2.0+ / LGPL-2.1+ / MPL-1.1 (üçünden biri seçilebilir); yalnızca bağımlılık
  olarak kullanılır. `en_US` kalıp dosyasının lisansı uygulamada ayrıca kontrol edilecek.

## 6. Sözlük

### Token düzeni

| ID aralığı | İçerik | Sayı |
|---|---|---:|
| 0–13 | Özel tokenler (aşağıda) | 14 |
| 14–31 | Ayrılmış (ileride kullanım için) | 18 |
| 32–287 | Baytlar `<0x00>`–`<0xFF>` | 256 |
| 288–297 | Rakamlar `0`–`9` | 10 |
| 298–367 | Harfler (35 küçük + 35 büyük) | 70 |
| 368–~410 | Noktalama ve semboller | ~40 |
| ~410–8.191 | Heceler (iki dil, `▁`'lı ve `▁`'sız), sıklığa göre | ~7.780 |

### Özel tokenler

| ID | Token | Görev |
|---:|---|---|
| 0 | `<pad>` | Blok doldurma; kaybı maskelenir |
| 1 | `<bos>` | Belge başı |
| 2 | `<eos>` | Belge sonu |
| 3 | `⟨B⟩` | Sonraki Türkçe kelimenin ilk harfi büyük |
| 4 | `⟨BB⟩` | Sonraki Türkçe kelimenin tamamı büyük |
| 5 | `▁` | Tek başına boşluk |
| 6 | `\n` | Satır sonu |
| 7 | `\t` | Sekme |
| 8 | `<\|sistem\|>` | Sohbet: sistem mesajı |
| 9 | `<\|kullanici\|>` | Sohbet: kullanıcı mesajı |
| 10 | `<\|asistan\|>` | Sohbet: asistan mesajı |
| 11 | `<\|son\|>` | Sohbet: mesaj sonu |
| 12 | `⟨B:en⟩` | Sonraki İngilizce kelimenin ilk harfi büyük |
| 13 | `⟨BB:en⟩` | Sonraki İngilizce kelimenin tamamı büyük |

### Sözlük boyutu: 8.192

| Sözlük | Hece yeri | Değerlendirme |
|---:|---:|---|
| 4.096 | ~3.680 | İki dil için dar; İngilizcede yedek oranı yüksek olur. Pilotta karşılaştırılacak. |
| **8.192** | **~7.780** | **Varsayılan.** Türkçede ~8 bin farklı hece var; İngilizcede çok daha fazla. |

Hece yeri iki dile **sıklığa göre** dağılır (örnekleme %70 Türkçe / %30 İngilizce). Bir hece iki
dilde de geçebilir (`an`, `ten`); sözlükte tek bir token olarak bulunur.

### Sözlüğü oluşturma

1. Eğitim karışımından temsilî ~1 GB örnek al (%70 Türkçe, %30 İngilizce).
2. Türkçe ve İngilizce kelime sıklık tablolarını çıkar (dil seçimi için).
3. Ön bölme, dil seçimi, büyük harf ve heceleme uygula; her hece birimini (`▁gü`, `gü`) say.
4. En sık `N` birimi sözlüğe al (`N = 8.192 − sabit kısım`).
5. **Kapsama raporu** üret, dil bazında: hece tokeni / harf yedeği / bayt yedeği oranları ve
   kelime başına token sayısı. Hedef: yedeğe düşen token oranı her iki dilde **%5'in altında**.
6. Sözlüğü ve sıklık tablolarını tek bir JSON dosyasında kaydet:

```json
{
  "surum": 1,
  "bosluk_modu": "onek",
  "boyut": 8192,
  "tokenler": ["<pad>", "<bos>", "..."],
  "dil_tablolari": {"tr": {"bir": 123456}, "en": {"the": 234567}}
}
```

## 7. Kodlama ve çözme

**Kodlama (kelime başına):**

1. Dili seç.
2. Büyük harf türünü belirle, dilin kuralıyla küçült, gerekirse dile özel işaret ekle.
3. Dilin yöntemiyle hecele. Her hece için sırayla dene: `▁`'lı hece (ilk hecede, öncesinde
   boşluk varsa) → hece → harfler → baytlar.
4. Sonucu önbelleğe al (anahtar: kelime ve önceki kelimenin dili).

**Çözme:** Tokenleri sırayla birleştir:

- `▁` → boşluk
- `⟨B⟩` / `⟨BB⟩` → sonraki kelimeye `tr_buyuk`; `⟨B:en⟩` / `⟨BB:en⟩` → `upper()`
- Ardışık bayt tokenlerini topla ve UTF-8 olarak çöz

Çözmenin dil bilmesine gerek yoktur. Model üretim sırasında geçersiz bir bayt dizisi üretirse
`errors="replace"` kullanılır.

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
├── sabitler.py        # özel tokenler, harf ve ünlü kümeleri, noktalama listesi
├── harf.py            # tr_kucuk, tr_buyuk, büyük harf türü
├── on_bolme.py        # düzenli ifadeyle parçalara ayırma
├── dil.py             # kelime düzeyinde dil seçimi, sıklık tabloları
├── heceleme_tr.py     # Türkçe kural tabanlı heceleme
├── heceleme_en.py     # İngilizce heceleme (pyphen)
├── sozluk.py          # Sozluk: oluştur, kaydet, yükle, kapsama raporu
└── tokenizer.py       # SeslemTokenizer: encode, decode, encode_batch
```

## Testler

```
tests/tokenizer/
├── test_harf.py          # İ/ı dönüşümleri, büyük harf türleri, dile özel işaretler
├── test_dil.py           # dil seçimi örnekleri
├── test_heceleme_tr.py   # doğrulanmış Türkçe örnekler ve kenar durumlar
├── test_heceleme_en.py   # İngilizce örnekler
└── test_tokenizer.py     # kayıpsızlık: Türkçe, İngilizce, karışık, emoji, kod, çoklu boşluk, \r\n
```

Kayıpsızlık testi, rastgele üretilmiş Unicode metinler üzerinde de çalıştırılmalıdır.

## Performans hedefi

- ~13 GB metni CPU'da birkaç saatte tokenize etmek (önbellek + çoklu süreç).
- Çıktı `uint16` (sözlük 65.536'dan küçük), `np.memmap` ile okunacak `.bin` dosyaları.
