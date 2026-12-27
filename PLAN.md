# Seslem — Proje Planı

Sıfırdan eğitilen, hece tabanlı, hiyerarşik, **iki dilli** (Türkçe + İngilizce) bir dil modeli.
Amaç: CV ve hobi için özgün, iki dilde basit düzeyde sohbet edebilen bir model.

## Kararlar

### Tokenizer: iki dilli, hece tabanlı
- Her token bir hece. Sözlük 8.192 (pilotta 4.096 ile karşılaştırılacak).
- Dil kelime düzeyinde seçilir: Türkçeye özgü harfler, sonra eğitim verisinden kelime sıklık tabloları.
- Türkçe: kural tabanlı heceleme. İngilizce: heceleme kalıpları (pyphen, `en_US`).
- Sözlükte olmayan hece → harflere bölünür; sözlükte olmayan karakter → UTF-8 baytlarına.
  "En benzer heceye çevirme" yok; metin her zaman kayıpsız geri kurulur.
- Rakamlar ve semboller tek tek token.
- Büyük harf için dile özel işaret tokenleri (`⟨B⟩` Türkçe, `⟨B:en⟩` İngilizce); sözlükte yalnızca küçük harf.
- Boşluk: kelimeden önceki boşluk heceye `▁` öneki olarak eklenir (varsayılan).
- Türkçede ~8.000 farklı hece var; kelime başına ~3,2 hece.
- İlgili çalışma: HeceTokenizer (Gulgonul, 2026; encoder, arama için). Seslem üretken (decoder) bir model.

Ayrıntılar: [docs/tokenizer.md](docs/tokenizer.md)

### Mimari: hiyerarşik, Seslem-300M
1. Hece gömmesi (d=512)
2. Nedensel CNN encoder: 8 hece → 1 blok (8× küçültme)
3. Yoğun global transformer: 1.024 blok = 8.192 hece (~2.550 kelime), ~270M
4. Yerel decoder: önceki hece gömmesi + blok özeti + konum gömmesi → causal CNN → MLP → hece tahmini
   (otoregresif; eğitimde paralel, üretimde adım adım)

Toplam 296,04M parametre; hece başına ~55M işlem. Pilot (Seslem-20M): 22,56M.

Ayrıntılar: [docs/mimari.md](docs/mimari.md)

### Blok kuralları
- EOS blok ortasına gelirse bloğun kalanı PAD; PAD kaybı maskelenir.
- Her belge ve her sohbet mesajı yeni bir blokla başlar.
- Üretimde yarım kalan son blok, yerel decoder tarafından tamamlanır.

### Eğitim
- Bütçe: **parametre başına 20 token** → ~6 milyar hece. **%70 Türkçe (~4,2B), %30 İngilizce (~1,8B).**
- Veri: 20 kaynaktan ~13,4 GB metin (TR 15 kaynak ~7,4 GB, EN 5 kaynak ~6 GB). Tokenize ~10,5 GB.
  Ayrıntılar: [docs/veri.md](docs/veri.md)
- SFT: ~50 bin konuşma (~35 bin TR, ~15 bin EN) + iki dilli Seslem kimlik seti.
- Donanım: **15 × T4**, veri paralelliği (DDP). Ön eğitim ~2–3 saat.
- fp16 + GradScaler (T4 bf16 desteklemiyor), torch.compile, AdamW, WSD öğrenme oranı programı.
- Global batch ~0,5M hece, ~12 bin adım. Checkpoint 30 dakikada bir.
- Ayrıntılar: [docs/egitim.md](docs/egitim.md)

### Lisans
- Kod ve ağırlıklar: Apache 2.0.
- Veri atıfları `ATTRIBUTION.md` dosyasında tutulacak.

## Aşamalar

- [x] 0. Tasarım: veri setleri, tokenizer, mimari (`docs/`)
- [ ] 1. Veri indirme, temizleme, hece tokenizer'ı (CPU oturumu)
- [ ] 2. Pilot (20M): sözlük boyutu, 4× / 8× sıkıştırma, boşluk modu
- [ ] 3. Temel model: hece + standart transformer
- [ ] 4. Hiyerarşik model (aynı veri, aynı bütçe)
- [ ] 5. SFT: özgün Türkçe sohbet seti
- [ ] 6. Karşılaştırma: BPB, hız, Türkçe testler, sohbet kalitesi
- [ ] 7. Yayın: Hugging Face, GitHub, demo

## Kod aşamaları

Her aşama kendi testleriyle biter. Sürüm, aşama tamamlanınca yükseltilir.

| # | Aşama | Konum | Sürüm | Bitti sayılması için | Durum |
|---:|---|---|---|---|:-:|
| 1 | Tokenizer: harf dönüşümleri, ön bölme, TR/EN heceleme, dil seçimi, `encode`/`decode` | `src/seslem/tokenizer/` | 0.2.0 | Her türlü metinde kayıpsızlık testleri geçer | ⬜ |
| 2 | Sözlük oluşturma: dil tabloları, 8.192'lik sözlük, kapsama raporu | `tokenizer/sozluk.py`, `scripts/` | 0.3.0 | ~1 GB örnekte gerçek hece ve yedek oranları ölçülür | ⬜ |
| 3 | Veri hattı: akışla okuma, temizlik, tekrar ayıklama, tokenize, `uint16` parçalar, blok hizalaması, sohbet şablonu | `src/seslem/data/` | 0.4.0 | ~250 MB pilot verisi hazır | ⬜ |
| 4 | Model: katmanlar, encoder, global transformer, yerel decoder | `src/seslem/model/` | 0.5.0 | Şekil, parametre ve nedensellik testleri geçer | ⬜ |
| 5 | Eğitim döngüsü: DDP, fp16 + GradScaler, WSD, checkpoint, kayıt | `src/seslem/train/` | 0.6.0 | Tek GPU'da minik eğitimde kayıp düşer; checkpoint'ten devam çalışır | ⬜ |
| 6 | Değerlendirme: kaynak ve dil bazında BPB, TR/EN testler, örnek üretim | `src/seslem/eval/` | 0.7.0 | Pilot modeli uçtan uca değerlendirilir | ⬜ |
| 7 | Pilot (Seslem-20M): sözlük, boşluk modu, 4×/8×, karşılaştırma modelleri | `notebooks/`, `docs/` | — | Ayarlar kesinleşir, sonuçlar DEVLOG'a yazılır | ⬜ |
| 8 | Tam veri ve ön eğitim (Seslem-300M, ~6B hece, 15 T4) | `data/`, `train/` | 0.8.0 | Eğitim biter, BPB raporlanır | ⬜ |
| 9 | Üretim ve SFT: önbellekli üretim, SFT verisi, kimlik seti, sohbet eğitimi | `model/uretim.py`, `train/` | 0.9.0 | İki dilde sohbet örnekleri | ⬜ |
| 10 | Yayın: model kartı, `ATTRIBUTION.md`, Hugging Face, demo | kök dizin | 1.0.0 | Model yayında | ⬜ |

- 4. ve 5. aşamalar 3. aşamayla paralel yürüyebilir (model sahte veriyle test edilir).
- 3. aşamanın pilot verisi 7. aşamadan önce hazır olmalı.
- Tüm veri (8. aşama), pilot ayarları kesinleşmeden tokenize edilmez.

## Ertelenen fikirler
- MTP (çıkarım hızı)
- MoE (global transformer'ın MLP katmanlarında)
- SSM / hibrit O(n) mimari
- Difüzyon modeli
- Morfolojik tokenizer

## Açık sorular
- Hece sözlük boyutu: 2.048 mi 4.096 mı (1.024'te hecelere yalnızca ~610 yer kalıyor)
- Sıkıştırma oranı: 4× mü 8× mi
- Boşluk: önek `▁` (varsayılan) ile ayrı token pilotta karşılaştırılacak
- İngilizce hecelemede kelime başına token sayısı (tahmin ~1,8)
- Parametre başına 20 hece, BPE cinsinden ~11'e denk geliyor; sonuç zayıf çıkarsa veri artırılabilir
