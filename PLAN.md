# Mozaik — Proje Planı

Sıfırdan eğitilen, **bayt tabanlı**, hiyerarşik, **iki dilli** (Türkçe + İngilizce) bir dil modeli.
Deneysel bir model mimarisi çalışmasıdır.

## Kararlar

### Girdi: UTF-8 baytları
- Tokenizer yok: metin doğrudan baytlar olarak girer. Sözlük 272 (256 bayt + özel tokenler).
- Kayıpsız ve evrensel: Türkçe, İngilizce, emoji, kod; bilinmeyen token yok.
- Anlamlı birimleri (harf, hece, kelime parçası) iki aşamalı CNN encoder öğrenir.

Ayrıntılar: [docs/tokenizer.md](docs/tasarim/tokenizer.md)

### Mimari: hiyerarşik, Mozaik-150M
1. Bayt gömmesi (d=384)
2. Encoder 1 (bayt düzeyi) → 4× → Encoder 2 (birim düzeyi, ~hece) → 6× → **kelime sınırlı blok**
   (24 konumluk yuva, ortalama ~20 bayt metin); sabit modda 4× → 16 baytlık blok (**toplam 16×**)
3. Yoğun global transformer: 1.024 blok = 24.576 konum ≈ 20.500 bayt (~3.000 kelime); sabit modda
   16.384 bayt (~2.400 kelime); d=768, 20 katman, 12 / 4 head; ~126M
4. Decoder 2 (birim düzeyi) → Decoder 1 (bayt düzeyi): otoregresif; eğitimde paralel, üretimde adım adım

Bloklar varsayılan olarak kelime sınırlıdır (`block_mode = "word"`, v0.8.35); sabit 16 baytlık
bloklar `block_mode = "fixed"` ile seçilir. Aşağıda "Kelime sınırlı bloklar".

Toplam 153,65M parametre (bağımsız `lm_head` dahil; MTP başlığı varsayılan kapalı); metin baytı
başına ~18,5M işlem. Sabit bloklarla 151,68M ve ~18,1M. Pilot (Mozaik-20M): 24,12M (sabit bloklarla
23,46M). Yayındaki pilot v2 (kelime sınırlı bloklar, 6.242 adım); eski mimarideki v1 güncel kodla
açılmaz, Hugging Face reposunun geçmişinde duruyor.

**Model boyutu 300M → 150M (v0.8.42):** Hesap bütçesini düşürmek için ana model küçültüldü. Yalnızca
global transformer değişti (d 1.024 → 768, 24 → 20 katman, 16 → 12 head, MLP 2.816 → 2.048; head
boyutu 64 aynı); encoder ve decoder aynı kaldı. Veri bütçesi de yarıya indi (~13,5 milyar bayt) ve en
kaliteli 14 kaynak kaldı. Ön eğitim hesabı ~4,1×10¹⁸'den ~1,5×10¹⁸ FLOP'a iner (~%37).

Ayrıntılar: [docs/mimari.md](docs/tasarim/mimari.md)

### Blok kuralları
- Belge ya da mesaj sonu blok ortasına gelirse bloğun kalanı `<pad>`; kaybı maskelenir.
- Her belge ve her sohbet mesajı yeni bir blokla başlar (kelime sınırlı modda 24 konumluk yuva, sabit modda 16 bayt).
- Kelime sınırlı modda blok, en az 16 konum dolduktan sonraki ilk boşlukta kapanır; kalanı `<pad>`.
  Üretimde bu dolgular kendiliğinden eklenir.
- Üretimde yarım blok ve birim, yerel decoder tarafından tamamlanır.

### Kelime sınırlı bloklar (varsayılan, v0.8.35'te yazıldı)
Sabit 16 baytlık bloklar kelimeleri bölüyor: repodaki metinlerde blok sınırlarının ~%73'ü bir kelimenin
ortasına düşüyor. Kelime başı bloğun sonlarına denk gelince büyük model son baytları görmemiş olur ve
kelimeyi küçük yerel decoder seçer. Kelime sınırlı bloklar **varsayılandır**; sabit bloklar
karşılaştırma için seçenek olarak kalır (`configs/pilot-fixed.toml`).

- **Ayar:** `[model] block_mode = "word" | "fixed"` (varsayılan `"word"`), yanında en az doluluk
  (`word_min_fill = 16`) ve yuva boyu (`units_per_block = 6`: **en çok 24 bayt**). Mimari ayarıdır:
  checkpoint'e kaydedilir, farklı ayarla devam edilemez. `block_mode` alanı olmayan eski
  checkpoint'ler sabit bloklarla yüklenir.
- **Tasarım (sabit yuva):** Her blok sabit uzunlukta bir yuvadır: **24 bayt = 6 birim**. En az 16 bayt
  dolduktan sonraki ilk boşlukta (boşluk, sekme, satır sonu) blok kapanır ve yuvanın kalanı `<pad>`
  olur; boşluk gelmezse yuva dolunca kapanır. Tensörler dikdörtgen kalır, encoder ve decoder büyük
  ölçüde aynı kalır. Başlıca değişenler veri düzeni ve üretim döngüsü: kural tetiklenince dolgu
  kendiliğinden eklenir, tahmin edilmez.
- **Nedensellik:** Sınır kararı yalnızca görülmüş baytlara dayanır. Belgeler ve mesajlar yine blok
  başında başlar; belge yalıtımı aynen çalışır.
- **Beklenti (repo metinlerinde simülasyon, 16 / 24):** blok başına ortalama ~20 dolu bayt; blok
  başında başlayan kelime oranı ~%6'dan ~%26–29'a çıkar; hesap eski 300M planında kabaca −%5,
  150M'de ~+%2. Bir blok 2–3
  kelime taşıdığı için yalnızca ilk kelime hizalanır; kazanç sınırlı olabilir.
- **Neden en çok 24, 32 değil (aynı simülasyon, en az doluluk 16):**

  | Yuva | Hizalı kelime (TR / EN) | Dolgu payı | Hesap (eski 300M planı) |
  |---|---:|---:|---:|
  | **24** | %29 / %26 | ~%17 | ~−%5 |
  | 32 | %32 / %28 | ~%35 | ~+%3–5 |

  32 hizalanan kelime oranını yalnızca 2–3 puan artırıyor; buna karşılık hesap ~10 puan, bayt
  düzeyindeki konum sayısı ve bellek %33 artıyor, 24–31. baytlar büyük modelin özetinden daha da
  uzakta kalıyor. 24'te blokların ~%19–24'ü bir kelimenin ortasından zorla kesiliyor (ölçülen metinler
  kod ve tablo içerdiği için bu oran düz metinde daha düşük); zorla kesilen blok bugünkünden kötü değil.
- **Sonuçları:** Modelin `block_size`'ı 24 (6 birim) olur; 1.024 blok 24.576 konum yer kaplar ve ~20.500
  bayt metin taşır. Birim → blok birleştirmesi ve decoder'ın konuma özel yuvaları 6 birime göre olur
  (+2,0M parametre: 153,65M; pilot 24,12M). Ölçülen dolgu oranı: proje belgelerinde metin baytı
  başına 1,20 konum; eğitim betikleri bu oranı eğitim verisinden ölçüp adım sayısına yansıtır.
- **Sıra:**
  - [x] Blok içi konum tanısının kazanç tahmini, kuralın gerçekten blok başına taşıyacağı kelime
    başlarına göre düzeltildi (v0.8.34): tanı kuralı değerlendirme metninde çalıştırıp her kelime
    başını yeni konumunun ölçülen maliyetiyle fiyatlıyor.
  - [x] Kelime sınırlı bloklar yazıldı (v0.8.35): `block_mode` (varsayılan `"word"`), `BlockLayout`
    ile veri düzeni, SFT, sohbet şablonu, üretim (dolgular kendiliğinden), değerlendirme ve tanı,
    testler iki modda (nedensellik, paketli belge eşdeğerliği, önbellekli üretim = önbelleksiz
    forward), belgeler ve diyagramlar. Pilot ve 150M yapılandırmaları `"word"` kullanır; sabit bloklu
    karşılaştırma pilotu `configs/pilot-fixed.toml`.
  - [x] Pilot v2 kelime sınırlı bloklarla eğitildi (6.242 adım; doğrulama BPB'si TR 2,158 · EN 1,866
    · toplam 2,077).
  - [ ] Karşılaştırma için aynı veri ve adım başına aynı blok sayısıyla `"fixed"` bir pilot eğitilir
    (`configs/pilot-fixed.toml`); iki pilotta blok içi konum tanısı okunur
    ([degerlendirme.md](docs/kullanim/degerlendirme.md#blok-içi-konum-tanısı)).
  - [ ] Sabit bloklar açıkça daha iyi çıkarsa varsayılan `"fixed"`e döner; değilse Mozaik-150M `"word"`
    ile eğitilir (eşitlikte de `"word"`: 150M'de hesap farkı ~%2 ile önemsiz, kelimeler blok başında
    açılır).

### Eğitim
- Bütçe: **parametre başına ~90 bayt → ~13,5 milyar bayt** (≈ 40 hece ≈ 20 BPE tokeni, Chinchilla;
  153,65M parametreyle ~88).
- Pay: **%50 Türkçe (~6,76B bayt), %50 İngilizce (~6,75B bayt).**
- Bağlam: **24.576 konum → 1.024 blok** (~20.500 bayt metin; kelime sınırlı bloklar), tüm eğitim
  boyunca. Sabit modda 16.384 bayt → 1.024 blok (16× sıkıştırma).
- Veri: 14 kaynaktan ~11,65 GB benzersiz metin (TR 9 kaynak ~4,9 GB, EN 5 kaynak ~6,75 GB). Pilot
  ilk plandaki 20 kaynaklık karışımı kullanır (dondurulmuş).
  Ayrıntılar: [docs/veri.md](docs/tasarim/veri.md)
- SFT: ~50 bin konuşma (~25 bin TR, ~25 bin EN) + iki dilli Mozaik kimlik seti.
- Eğitim sırasında belirli aralıklarla TR ve EN örnek çıktılar üretilir.
- Donanım: pilot **1 × L4**; base ve SFT için henüz belli değil. Birden fazla GPU'da veri paralelliği (DDP).
- GPU'ya göre bf16 ya da fp16 + GradScaler, torch.compile, hibrit Muon + AdamW (SFT'de AdamW), WSD öğrenme oranı programı, `z_loss`; 1 adımlık MTP kodda var ama varsayılan kapalı (v0.8.33).
- Global batch hedefi ~60 dizi (~1,2M bayt metin; sabit bloklarla ~1M bayt), ~11 bin adım (sabit
  bloklarla ~14 bin). `mozaik-150m-base.toml` biriktirme sayısını GPU sayısından hesaplar.
  `steps = "auto"` tahmin üretir ve eğitim gerçek metin baytı bütçesine göre ilerler.
  Ara kayıtlar 30 dakikada veya 1.000 adımda bir yazılır.
- Ayrıntılar: [docs/egitim.md](docs/egitim/egitim.md) · Değerlendirme: [docs/degerlendirme.md](docs/kullanim/degerlendirme.md)

### Hassasiyet ve kayıt biçimi
- **Eğitim:** karışık hassasiyet. Hesaplama bf16 (Ampere ve sonrası: A100, L4, H100); bf16
  desteklemeyen kartlarda (T4) fp16 + GradScaler. Ağırlıkların asıl kopyası ve optimizer durumu
  her zaman **fp32**; tamamen bf16 eğitim yok.
- **Eğitim checkpoint'leri** (`step_*.pt`) fp32 ağırlıkları ve optimizer durumunu içerir.
  Son kayıt `last.pt` veya `latest.json` üzerinden bulunur. Eğitim kayıtları yayımlanmaz.
- **Yayın:**

| Model | Yayınlanan | Not |
|---|---|---|
| Pilot (20M) | fp32 `.pt` + safetensors (91 MB) | v2 yayında. Eski v1 güncel kodla çalışmaz. |
| Base (150M) | **bf16 safetensors** (~307 MB) + **fp32** (~615 MB) | bf16 çıkarım için, fp32 ince ayar için |
| SFT (150M) | **bf16 safetensors** (~307 MB) | fp32 kopya arşivde kalır |

- SFT, base'in **fp32** dosyasından başlar (bf16'dan değil).
- int8 dosyası kaydedilmez; `--precision int8` yüklerken oluşturur. bf16 dosya CPU'da fp32'ye
  çevrilerek çalışır.
- bf16 safetensors dışa aktarma hazır (`export_safetensors`, v0.8.28). Base yayınından önce fp32 ve
  bf16 BPB farkı ölçülüp model kartına yazılır.

### Çıkarım
- KV önbelleği (~21 MB, tam bağlam), konvolüsyon durum önbelleği, ön doldurma, akışlı UTF-8 çözme,
  fp16 / int8 / int4, `torch.compile` + CUDA graphs.
- Ayrıntılar: [docs/cikarim.md](docs/kullanim/cikarim.md)

### Lisans
- Kod ve ağırlıklar: Apache 2.0.
- Veri atıfları `ATTRIBUTION.md` dosyasında tutulacak.

## Aşamalar

- [x] 0. Tasarım: veri setleri, girdi, mimari, eğitim (`docs/`)
- [x] 1. Kod: bayt girdisi, veri hattı, model, eğitim, değerlendirme
- [x] 2. Pilot (Mozaik-20M): kelime sınırlı bloklarla eğitim, ~2 GB veri, tek GPU'da,
  `scripts/pilot/` betikleriyle ([docs/pilot.md](docs/egitim/pilot.md)). v1 eski mimariyle
  (`v0.8.16`) eğitilip yayınlandı. Pilot v2 güncel mimariyle (`v0.8.35`, kelime sınırlı bloklar)
  6.242 adım eğitildi ve yayınlandı (`mozaik-20m-v2`): doğrulama BPB'si TR 2,158 · EN 1,866 ·
  toplam 2,077.
- [ ] 3. Ön eğitim (Mozaik-150M)
- [ ] 4. SFT: iki dilli sohbet
- [ ] 5. Karşılaştırma ve rapor: BPB, hız, testler, sohbet kalitesi
- [ ] 6. Yayın: Hugging Face, GitHub, demo

## Kod aşamaları

Her aşama kendi testleriyle biter. Sürüm, aşama tamamlanınca yükseltilir.

| # | Aşama | Konum | Sürüm | Bitti sayılması için | Durum |
|---:|---|---|---|---|:-:|
| 1 | Bayt girdisi: `encode`/`decode`, özel tokenler, sohbet şablonu, blok hizalaması (kelime sınırlı ve sabit bloklar, v0.8.35) | `src/mozaik/tokenizer/` | 0.2.0 | Kayıpsızlık ve hizalama testleri geçer | Tamam |
| 2 | Veri hattı: akışla okuma, temizlik, tekrar ayıklama, `uint8` dosyalar + dizin, veri yükleyici | `src/mozaik/data/`, `scripts/data/download.py`, `scripts/data/process.py` | 0.3.0 | ~2 GB pilot verisi hazır | Tamam: pilot verisi hazırlandı, v1 pilotunda kullanıldı |
| 3 | Model: katmanlar, iki aşamalı encoder, global transformer, iki aşamalı decoder | `src/mozaik/model/` | 0.4.0 | Şekil, parametre ve nedensellik testleri geçer | Tamam |
| 4 | Eğitim döngüsü: DDP, fp16 + GradScaler, WSD, checkpoint, tqdm, ara örnek çıktılar | `src/mozaik/train/`, `scripts/{pilot,base,sft}/train.py`, `configs/` | 0.5.0 | Tek GPU'da minik eğitimde kayıp düşer; checkpoint'ten devam çalışır | Tamam: CPU'da doğrulandı |
| 5 | Çıkarım: KV ve konvolüsyon önbelleği, örnekleme, akışlı UTF-8, sohbet | `src/mozaik/inference/`, `scripts/{pilot,base}/generate.py`, `scripts/sft/chat.py` | 0.6.0 | Önbellekli üretim = önbelleksiz forward; pilot model metin üretir | Kısmen: eşdeğerlik doğrulandı; pilot v2 güncel mimaride metin üretiyor; pilot raporu bekleniyor |
| 6 | Değerlendirme: dil ve kaynak bazında BPB, TR/EN testler, sohbet seti | `src/mozaik/eval/`, `scripts/{pilot,base,sft}/evaluate.py` | 0.7.0 | Pilot modeli uçtan uca değerlendirilir | Kısmen: kod hazır; pilot raporu (`reports/pilot.md`) henüz üretilmedi |
| 7 | Pilot (Mozaik-20M, bayt + kelime sınırlı bloklar): uçtan uca deneme, ara örnek çıktılar | `configs/pilot.toml`, `configs/pilot-fixed.toml`, `notebooks/pilot_train.ipynb`, `scripts/pilot/` (1 × L4) | 0.8.0 | [docs/pilot.md](docs/egitim/pilot.md) kontrol listesi tamam | Kısmen: v1 (eski mimari) ve v2 (kelime sınırlı bloklar, 6.242 adım) eğitildi, v2 yayında; v2 değerlendirme raporu ve kontrol listesi bekleniyor |
| 7a | Eğitim ve veri akışı iyileştirmeleri | [Optimizasyon kılavuzu](docs/egitim/optimizasyon.md) | 0.9.0 | CPU ve kesintiden devam testleri geçer | Tamam |
| 8 | Tam veri ve ön eğitim (Mozaik-150M, ~13,5B bayt) | `configs/mozaik-150m-base.toml`, `scripts/base/`, `scripts/bash/base.sh`, `notebooks/base_train.ipynb` | 0.10.0 | Eğitim biter, BPB raporlanır | Bekliyor |
| 9 | SFT: sohbet verisi, kimlik seti, sohbet eğitimi | `configs/mozaik-150m-sft.toml`, `scripts/sft/`, `scripts/bash/sft.sh`, `notebooks/sft_train.ipynb` | 0.11.0 | İki dilde sohbet örnekleri | Bekliyor |
| 10 | Yayın: model kartı, `ATTRIBUTION.md`, Hugging Face, demo | kök dizin | 1.0.0 | Model yayında | Bekliyor |

- 3. ve 4. aşamalar 2. aşamayla paralel yürüyebilir (model sahte veriyle test edilir).
- 2. aşamanın pilot verisi 7. aşamadan önce hazır olmalı.
- Tüm verinin (8. aşama) indirilmesine v1 pilotundan sonra başlandı (bellek ve okuma düzeltmeleri
  v0.8.17–0.8.18).

### 0.9.0 doğrulaması

- [x] Bayt bütçesi, toplu Muon işlemleri, kayıp hesaplama ve eğitim profili.
- [x] AMP belge yalıtımı, sonlu gradyan kontrolü ve reddedilen güncellemeler.
- [x] Sınırlı kuyruk, disk tabanlı tekrar denetimi, bellek eşlemeli dizinler ve SFT.
- [x] Parçalı indirme, yeniden deneme, veri bütünlüğü ve aşamaların örtüşmesi.
- [x] CPU üzerinde iki süreçli dağıtık doğrulama ve kesintiden devam.
- [ ] Eğitim donanımında bellek, hız ve doğrulama BPB'sini aynı veriyle ölç.
- [ ] Gerçek Hub kaynaklarıyla indirme hızını ve bağlantı kesintisinden devamı ölç.

## Ertelenen fikirler
- Hece sınırlı bayt blokları (kelime sınırlı bloklar v0.8.35'te yazıldı; hece sınırı ertelendi)
- MTP: 1 adımlık başlık v0.8.31'den beri kodda; v0.8.33'ten beri varsayılan kapalı (katkısı belirsiz,
  maliyeti ~%7; sabit bloklarda ~%6). Pilotta eşit hesapla karşılaştırma ve MTP ile hızlı çıkarım
  (spekülatif çözme) sonraya bırakıldı.
- MoE (global transformer'ın MLP katmanlarında)
- SSM / hibrit O(n) mimari
- Difüzyon modeli

## Açık sorular
- Bayt düzeyinde aktivasyon belleği seçilecek GPU'ya sığıyor mu (gradient checkpointing hazır, base
  ayarında açık)
- Vikipedi, FinePDFs-Edu ve Wikisource'un gerçek Türkçe boyutları
- ~11,65 GB benzersiz metne dizinler, geçici dosyalar, ham veri ve ara kayıtlar ekleniyor.
  Eğitim ortamındaki disk ihtiyacı ilk hazırlıktan sonra ölçülecek.
