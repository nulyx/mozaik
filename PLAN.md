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
- Türkçede ~8.000 farklı hece var; kelime başına ~3,2 hece.
- İlgili çalışma: HeceTokenizer (Gulgonul, 2026; encoder, arama için). Seslem üretken (decoder) bir model.

### Mimari: hiyerarşik (~300M)
1. Hece gömmesi (d=512)
2. Nedensel CNN encoder: 8 hece → 1 blok (8× küçültme)
3. Yoğun global transformer: 1.024 blok = 8.192 hece (~2.550 kelime), ~270M
4. Yerel decoder: önceki hece gömmesi + blok özeti + konum gömmesi → causal CNN → MLP → hece tahmini
   (otoregresif; eğitimde paralel, üretimde adım adım)

Ayrıntılar: [docs/mimari.md](docs/mimari.md)

### Blok kuralları
- EOS blok ortasına gelirse bloğun kalanı PAD; PAD kaybı maskelenir.
- Her belge ve her sohbet mesajı yeni bir blokla başlar.
- Üretimde yarım kalan son blok, yerel decoder tarafından tamamlanır.

### Eğitim
- Veri: ~10–20 milyar hece. FineWeb2 Türkçe ağırlıklı, biraz Vikipedi, ~%10–15 İngilizce ve matematik.
- bf16, FlashAttention, torch.compile, fused AdamW veya Muon, WSD öğrenme oranı programı.
- Donanım: Colab Pro (A100 40 GB / L4). 20 milyar hece ≈ 20–28 saat A100.
- Checkpoint'ler 30 dakikada bir Drive'a.

### Lisans
- Kod ve ağırlıklar: Apache 2.0.
- Veri atıfları `ATTRIBUTION.md` dosyasında tutulacak.

## Aşamalar

- [ ] 1. Veri indirme, temizleme, hece tokenizer'ı (CPU oturumu)
- [ ] 2. Pilot (20M): sözlük boyutu, 4× / 8× sıkıştırma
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
- Hece sözlük boyutu
- Sıkıştırma oranı: 4× mü 8× mi
- Boşluk: ayrı token mı, heceye önek mi
