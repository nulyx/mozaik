# Seslem — Proje Planı

Sıfırdan eğitilen, hece tabanlı, hiyerarşik bir Türkçe dil modeli.
Amaç: CV ve hobi için özgün, basit düzeyde sohbet edebilen bir model.

## Kararlar

### Tokenizer: hece tabanlı
- Her token bir hece. Sözlük 1.024–4.096 arası (pilotta seçilecek).
- Sözlükte olmayan hece → harflere bölünür; sözlükte olmayan karakter → UTF-8 baytlarına.
  "En benzer heceye çevirme" yok; metin her zaman kayıpsız geri kurulur.
- Rakamlar ve semboller tek tek token.
- Büyük harf için işaret tokeni; sözlükte yalnızca küçük harf.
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

Toplam 293,95M parametre; hece başına ~53M işlem. Pilot (Seslem-20M): 21,51M.

Ayrıntılar: [docs/mimari.md](docs/mimari.md)

### Blok kuralları
- EOS blok ortasına gelirse bloğun kalanı PAD; PAD kaybı maskelenir.
- Her belge ve her sohbet mesajı yeni bir blokla başlar.
- Üretimde yarım kalan son blok, yerel decoder tarafından tamamlanır.

### Eğitim
- Veri: **çeşitli.** 17 kaynaktan ~19 GB metin, ~8,9 milyar benzersiz hece; 1–3 turla ~18 milyar hece eğitim.
  Genel web, ansiklopedi, haber, forum, eğitici belgeler, kültür, bilim, masal, tarif, matematik, ~%10 İngilizce.
  Ayrıntılar: [docs/veri.md](docs/veri.md)
- SFT: 12 kaynaktan ~50 bin Türkçe konuşma + özgün Seslem kimlik seti.
- Donanım: **15 × T4**, veri paralelliği (DDP). Ön eğitim ~6–9 saat.
- fp16 + GradScaler (T4 bf16 desteklemiyor), torch.compile, AdamW, WSD öğrenme oranı programı.
- Global batch ~0,5M hece, ~36 bin adım. Checkpoint 30 dakikada bir.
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
- İngilizce metnin hece tokenizer'daki maliyeti
- Tokenize çıktı (~18 GB) nerede saklanacak (eğitim makinelerinin diski ya da paylaşılan depolama)
