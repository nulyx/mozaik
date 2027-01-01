# Pilot: Mozaik-20M

> Pilot v2, 0.9.0 öncesindeki örnekleyiciyle eğitildi. Yeni bir blok modu karşılaştırmasında
> iki pilotu da aynı işlenmiş veri ve kod sürümüyle yeniden çalıştırın. Öğrenme oranı denemeleri
> ve geçiş adımları [optimizasyon kılavuzunda](optimizasyon.md).

Mozaik-150M'yi eğitmeden önce, aynı mimarinin **küçük bir kopyası** uçtan uca eğitilir.
Pilot başka modellerle karşılaştırılmaz; iki sorusu vardır: **bayt + kelime sınırlı blok tasarımı
çalışıyor mu, ve 150M için her şey hazır mı?** Ayrıca aynı pilot sabit 16 baytlık bloklarla da
eğitilir; iki blok modu eşit hesapla karşılaştırılır (aşağıda "Blok modu karşılaştırması").

## Amaçlar

1. **Kodu doğrulamak:** Veri hattı, model, eğitim döngüsü, checkpoint, değerlendirme ve çıkarım
   ilk kez birlikte çalışır.
2. **Nedenselliği kanıtlamak:** Model geleceği görmüyor olmalı; kayıp "fazla iyi" düşmemeli.
3. **Öğrendiğini görmek:** Kayıp ve BPB düzgün düşmeli, ara örnek çıktılar adım adım anlamlılaşmalı.
4. **Ayarları belirlemek:** Öğrenme oranı, batch, bellek ve hız ölçümleri 150M'ye taşınır.

Pilot yalnızca **ön eğitimdir**; sohbet eğitimi (SFT) yapılmaz. SFT yalnızca Mozaik-150M için
planlanmıştır ([egitim.md](egitim.md)).

## Model

Ana modelle aynı yapı, daha küçük boyutlar ([mimari.md](../tasarim/mimari.md#yapılandırmalar)):

| Ayar | Mozaik-20M | Mozaik-150M |
|---|---:|---:|
| Blok modu | Kelime sınırlı (`"word"`): 24 konumluk yuva, en az 16 dolu | aynı |
| Bağlam | 24.576 konum → 1.024 blok (~20.500 bayt) | aynı |
| Bayt / birim / global boyut | 192 / 320 / 512 | 384 / 640 / 768 |
| Global katman | 6 | 20 |
| Parametre | **24,12M** | 153,65M |
| Metin baytı başına işlem | ~3,6M | ~18,5M |
| Sabit bloklarla (`pilot-fixed.toml`): blok, bağlam | 16 bayt (4 × 4); 16.384 bayt → 1.024 blok | aynı |
| Sabit bloklarla: parametre, bayt başına işlem | 23,46M, ~3,4M | 151,68M, ~18,1M |

## Veri

| | Değer |
|---|---|
| Miktar | **~2 GB** (parametre başına ~83 bayt; ana modelde ~88) |
| Karışım | Sabit pilot karışımı: %50 TR, %50 EN, 20 kaynak ([veri.md](../tasarim/veri.md#pilot-verisi-mozaik-20m)); ana modelin 14 kaynağı bunların içinde |
| Tekrar | Yok; her bayt bir kez görülür |
| Doğrulama | Her kaynaktan ayrılmış ~1 MB, ana modelle **aynı** doğrulama kümeleri |

Pilot karışımı, ilk (~26,7 milyar baytlık) plandaki oranlarla dondurulmuştur: her pilot (v2 ve sabit
bloklu karşılaştırma pilotu) aynı veriyle eğitilir. Mozaik-150M'nin karışımı bundan daha seçicidir
(daha zayıf 6 kaynak çıkarıldı); kaynaklar aynı olduğu için pilot sonuçları yine yol gösterir.

## Eğitim ayarları

| Ayar | Değer |
|---|---|
| Donanım | **1 × L4** (Google Colab) |
| Mikro batch | 8 dizi (× 24.576 konum; sabit bloklarda × 16.384 bayt), GPU'ya göre otomatik |
| Gradyan biriktirme | Global batch ~16 bin blok olacak şekilde (2 adım) |
| Global batch | 16 dizi = ~16 bin blok: kelime sınırlı bloklarda ~330K metin baytı, sabit bloklarda 256K bayt |
| Adım sayısı | ~6.200 (sabit bloklarda ~7.800); aynı ~2 GB veri, dolgu oranı eğitim verisinden ölçülür |
| Optimizer | Hibrit **Muon + AdamW** (`optimizer = "muon"`, ağırlık azaltma 0,1; `--optimizer adamw` ile değiştirilebilir) |
| Öğrenme oranı | Tepe 1,5e-3 (küçük model daha yüksek oran kaldırır) |
| Program | WSD: 300 adım ısınma → sabit → son %20'de azalma |
| Yardımcı kayıplar | `z_loss_weight = 1e-4`, MTP kapalı (`mtp_depth = 0`), belge yalıtımı |
| Hassasiyet | bf16 (otomatik) |
| Checkpoint | Her 1.000 adımda ve 15 dakikada bir; yarıda kalırsa otomatik devam |
| Süre | ~2,2 saat (tahmin, ~0,8 adım/s); sabit bloklarda ~2 saat (~1,06 adım/s). 20M'de yerel katmanlar ağır bastığı için kelime sınırlı bloklar metin baytı başına ~%7 daha fazla hesap ister |

## Pilotu çalıştırma

Pilot betikleri `scripts/pilot/` altındadır ve ana modelle aynı kodu kullanır
([betikler.md](../kullanim/betikler.md)):

```bash
python scripts/data/download.py --target pilot                     # 1a. veri indirme
python scripts/data/process.py  --target pilot                     # 1b. veri işleme: ~2 GB, %50 TR / %50 EN
python scripts/pilot/train.py                                      # 2. eğitim
python scripts/pilot/evaluate.py                                   # 3. değerlendirme ve rapor
python scripts/pilot/generate.py                                   # 4. kendi istemlerimizle deneme
```

| Betik | Görev |
|---|---|
| `data/download.py --target pilot` | Kaynakları Hugging Face'ten indirir (`--raw-dir` ile istenen klasöre) |
| `data/process.py --target pilot` | Ham veriden ~2 GB pilot verisini hazırlar (`--data-dir` ile istenen klasöre) |
| `pilot/train.py` | Mozaik-20M'i `configs/pilot.toml` ile eğitir (kelime sınırlı bloklar); batch ve adım sayısı `"auto"`; canlı BPB; sonunda `curves.png`. `--config configs/pilot-fixed.toml` sabit bloklu karşılaştırma pilotunu eğitir |
| `pilot/evaluate.py` | BPB (TR/EN), testler, örnek metinler, hız; `reports/pilot.md` |
| `pilot/generate.py` | İstemi biz yazarız, model devam ettirir (etkileşimli ya da `--prompt`) |

## Colab notebook'u

Pilot en kolay **`notebooks/pilot_train.ipynb`** ile Colab'da eğitilir. Notebook:

1. Drive'ı bağlar, repoyu klonlar ya da günceller (`git pull`) ve paketi kurar,
2. GPU'yu gösterir (T4: fp16, L4: bf16),
3. pilot verisini indirip işler (ikisi de Drive'a, tamamlananlar atlanır) ve yerel diske kopyalar,
4. `scripts/pilot/train.py` ile eğitir; `--checkpoint-dir` ile checkpoint'ler Drive'a yazılır,
5. BPB grafiğini ve son örnek metinleri gösterir.

Ayarlar notebook'ta değil `configs/pilot.toml`'dadır; notebook'ta yalnızca Drive klasörü, dal ve
isteğe bağlı öğrenme oranı seçilir. Oturum koparsa notebook baştan çalıştırılır, eğitim son
checkpoint'ten devam eder.

Base ve sohbet modeli için aynı yapıda `notebooks/base_train.ipynb` ve `notebooks/sft_train.ipynb`
vardır. Terminalde her şey tek komutla: `bash scripts/bash/pilot.sh`.

Notebook olmadan da olur: repoyu klonlayıp `pip install -e ".[data]"` ile kurun, betikleri
`!python scripts/...` ile çalıştırın ve `--out` olarak Drive'daki bir klasör verin.

## Ara örnek çıktılar

Pilot eğitiminde de model **her 250 adımda** örnek metin üretir; ana eğitimle aynı sabit istemler
ve her istemin kendi sabit tohumu kullanılır ([egitim.md](egitim.md#3-ara-örnek-çıktılar)):

```
"Türkiye'nin en kalabalık şehri"   "The history of mathematics"
"Bir varmış bir yokmuş,"           "Once upon a time,"
```

- Sıcaklık 0,8, top-p 0,95, en fazla 256 bayt.
- Terminalde ilerleme çubuğunun üstünde (`tqdm.write` ile) gösterilir ve `checkpoints/pilot/samples.jsonl`
  dosyasına yazılır.
- Sonunda `(eos)` yazan örneği model kendisi bitirmiştir; `(sınır)` yazan 256 bayta ulaşıp kesilmiştir.

Pilot küçük olduğu için örnekler şu sırayla gelişmeli; bu, modelin öğrendiğinin gözle görülen kanıtıdır:

| Aşama (yaklaşık) | Beklenen çıktı |
|---|---|
| İlk yüzlerce adım | Rastgele baytlar, bozuk karakterler |
| ~1.000 adım | Geçerli harfler, kelimeye benzeyen diziler, boşluklar |
| ~3.000 adım | Gerçek Türkçe ve İngilizce kelimeler; dil istemle uyumlu |
| Eğitim sonu (~6.200 adım; sabit bloklarda ~7.800) | Kısa, dilbilgisi açısından çoğunlukla doğru cümleler; anlam zayıf |

## Kontrol listesi

Pilot ancak bunların hepsi sağlanınca başarılı sayılır:

- [x] Tüm testler geçiyor (özellikle nedensellik ve önbellekli üretim = önbelleksiz forward)
- [ ] Eğitim kaybı düzgün düşüyor; ani çöküş ya da NaN yok
- [ ] Doğrulama BPB'si eğitim kaybıyla uyumlu düşüyor (kayıp düşüp BPB düşmüyorsa sızıntı ya da ezber şüphesi)
- [x] Türkçe ve İngilizce BPB ayrı ayrı raporlanıyor (v2: TR 2,158 · EN 1,866)
- [ ] Ara örnek çıktılar yukarıdaki sırayla gelişiyor; dil istemle uyumlu
- [ ] Checkpoint'ten devam etme aynı kayıp eğrisini sürdürüyor
- [x] Çıkarım çalışıyor: `scripts/pilot/generate.py` metin üretiyor, Türkçe harfler bozulmuyor
- [ ] Ölçümler kaydedildi: L4'te bayt/saniye, bellek, GradScaler davranışı
- [ ] Kelime sınırlı bloklarla (`block_mode = "word"`, varsayılan) eğitilen pilot, sabit bloklu
  pilotla (`configs/pilot-fixed.toml`) karşılaştırıldı; iki pilotta blok içi konum tanısı okundu
  ([degerlendirme.md](../kullanim/degerlendirme.md#blok-içi-konum-tanısı))

## Blok modu karşılaştırması

İki pilot aynı veriyi (aynı ~2 GB, aynı sıra) ve adım başına aynı sayıda bloğu (~16 bin) görür;
yalnızca blok modu değişir:

```bash
python scripts/pilot/train.py                                          # word: checkpoints/pilot
python scripts/pilot/train.py --config configs/pilot-fixed.toml        # fixed: checkpoints/pilot-fixed
python scripts/pilot/evaluate.py
python scripts/pilot/evaluate.py --config configs/pilot-fixed.toml --report reports/pilot-fixed.md
```

- Ölçüt doğrulama BPB'sidir (TR / EN / toplam). BPB yalnızca gerçek baytları sayar, dolgu sayılmaz;
  iki modun BPB'si doğrudan karşılaştırılabilir.
- Hesap: 20M'de kelime sınırlı pilot metin baytı başına ~%7 daha fazla işlem yapar (yerel
  katmanlar dolgu konumlarını da işler); 150M'de fark ~%2'ye iner. Karar 150M'nin hesabına göre
  verilir, pilottaki fark not edilir.
- Blok içi konum tanısı: kelime sınırlı pilotta kelime başlarının blok başındaki payı ve kelime başı
  BPB'sinin konuma göre profili; sabit pilotta kelime sınırlı blokların tahmini kazancı.

## Öğrenme oranı

`configs/pilot.toml`'daki tepe öğrenme oranı 1,5e-3; başka bir değer `--lr` ile verilir. İlk Colab
pilotunda 5e-3 (L4, bf16) kararlı çalıştı. Büyük modellerde genelde daha düşük oran gerekir;
150M için başlangıç 4e-4.

## Pilottan sonra

| Sonuç | Karar |
|---|---|
| Kontrol listesi tamam | Tam veri hazırlanır, Mozaik-150M eğitimine geçilir |
| Kayıp düşüyor ama örnekler gelişmiyor | Veri hattı ve örnekleme kodu incelenir |
| BPB beklenmedik şekilde çok düşük | Nedensellik testi; sızıntı aranır |
| Bellek yetmiyor | Bayt düzeyinde gradient checkpointing açılır |
| Sabit bloklar kelime sınırlı bloklardan açıkça iyi çıkıyor | Varsayılan `"fixed"`e döner |

Sonuçlar (BPB eğrileri, örnek çıktılar, hız, bellek, seçilen öğrenme oranı) `DEVLOG.md`'ye ve
`reports/pilot.md` dosyasına yazılır.

## Sonuçlar: pilot v2

Kelime sınırlı bloklarla (`configs/pilot.toml`) 6.242 adım. Model yayında:
[Hugging Face](https://huggingface.co/bilgicoderteam/Mozaik-20M-Pilot-Base) ·
[GitHub Releases](https://github.com/nulyx/mozaik/releases/tag/mozaik-20m-v2).

| Ölçüt (son adım, 6.242) | Değer |
|---|--:|
| Doğrulama BPB, Türkçe | **2,158** |
| Doğrulama BPB, İngilizce | **1,866** |
| Doğrulama BPB, toplam | **2,077** |
| Son eğitim kaybı | 1,0838 nat/bayt (≈ 1,564 bit/bayt) |

- Doğrulama BPB'si yalnızca gerçek metin baytlarını sayar (özel tokenler ve dolgu hariç); toplam,
  kaynakları bayt sayısıyla ağırlıklandırır ve her kaynaktan ~1 MB alındığı için kaynaklar kabaca
  eşit sayılır.
- Eğitim kaybı son 10 adımın ortalaması ve eğitim karışımında ölçülüyor; doğrulama toplamıyla
  doğrudan karşılaştırılamaz. Aradaki fark (~0,51 bit/bayt) kaynak bazında BPB ile incelenecek.
- Henüz yok: `reports/pilot.md` (kaynak bazında BPB, testler, blok içi konum tanısı), kayıp ve BPB
  eğrileri, sabit bloklu karşılaştırma pilotu.
