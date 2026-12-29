# Mozaik — Proje Planı

Sıfırdan eğitilen, **bayt tabanlı**, hiyerarşik, **iki dilli** (Türkçe + İngilizce) bir dil modeli.
Deneysel bir model mimarisi çalışmasıdır.

## Kararlar

### Girdi: UTF-8 baytları
- Tokenizer yok: metin doğrudan baytlar olarak girer. Sözlük 272 (256 bayt + özel tokenler).
- Kayıpsız ve evrensel: Türkçe, İngilizce, emoji, kod; bilinmeyen token yok.
- Anlamlı birimleri (harf, hece, kelime parçası) iki aşamalı CNN encoder öğrenir.

Ayrıntılar: [docs/tokenizer.md](docs/tasarim/tokenizer.md)

### Mimari: hiyerarşik, Mozaik-300M
1. Bayt gömmesi (d=384)
2. Encoder 1 (bayt düzeyi) → 4× → Encoder 2 (birim düzeyi, ~hece) → 4× → blok (**toplam 16×**)
3. Yoğun global transformer: 1.024 blok = 16.384 bayt (~2.400 kelime), ~271M
4. Decoder 2 (birim düzeyi) → Decoder 1 (bayt düzeyi): otoregresif; eğitimde paralel, üretimde adım adım

Toplam 299,19M parametre (bağımsız `lm_head` + 1 adımlık MTP dahil); bayt başına ~27M işlem. Pilot (Mozaik-20M): 23,84M (not: yayındaki v1 pilot `v0.8.16` eski mimariyle eğitildiği için `v0.8.30+` kodla çalışmaz; yeni pilot eğitilince güncellenecek).

Ayrıntılar: [docs/mimari.md](docs/tasarim/mimari.md)

### Blok kuralları
- Belge ya da mesaj sonu blok ortasına gelirse bloğun kalanı `<pad>`; kaybı maskelenir.
- Her belge ve her sohbet mesajı yeni bir blokla (16 bayt) başlar.
- Üretimde yarım blok ve birim, yerel decoder tarafından tamamlanır.

### Eğitim
- Bütçe: **parametre başına ~90 bayt → ~26,7 milyar bayt** (≈ 40 hece ≈ 20 BPE tokeni, Chinchilla).
- Pay: **%50 Türkçe (~13,4B bayt), %50 İngilizce (~13,3B bayt).**
- Bağlam: **16.384 bayt → 1.024 blok** (16× sıkıştırma), tüm eğitim boyunca.
- Veri: 20 kaynaktan ~24,4 GB benzersiz metin (TR 15 kaynak ~11,1 GB, EN 5 kaynak ~13,3 GB).
  Ayrıntılar: [docs/veri.md](docs/tasarim/veri.md)
- SFT: ~50 bin konuşma (~25 bin TR, ~25 bin EN) + iki dilli Mozaik kimlik seti.
- Eğitim sırasında belirli aralıklarla TR ve EN örnek çıktılar üretilir.
- Donanım: pilot **1 × L4**; base ve SFT için henüz belli değil. Birden fazla GPU'da veri paralelliği (DDP).
- GPU'ya göre bf16 ya da fp16 + GradScaler, torch.compile, hibrit Muon + AdamW (SFT'de AdamW), WSD öğrenme oranı programı, `z_loss`, 1 adımlık MTP.
- Global batch ~1M bayt, ~27 bin adım. Checkpoint 30 dakikada bir.
- Ayrıntılar: [docs/egitim.md](docs/egitim/egitim.md) · Değerlendirme: [docs/degerlendirme.md](docs/kullanim/degerlendirme.md)

### Hassasiyet ve kayıt biçimi
- **Eğitim:** karışık hassasiyet. Hesaplama bf16 (Ampere ve sonrası: A100, L4, H100); bf16
  desteklemeyen kartlarda (T4) fp16 + GradScaler. Ağırlıkların asıl kopyası ve optimizer durumu
  her zaman **fp32**; tamamen bf16 eğitim yok.
- **Eğitim checkpoint'leri** (`last.pt`, `step_*.pt`): fp32, optimizer durumuyla; yayınlanmaz.
- **Yayın:**

| Model | Yayınlanan | Not |
|---|---|---|
| Pilot (20M) | fp32 `.pt` + safetensors (91 MB) | Yayında; ayrı bf16 kopya gerekmez |
| Base (300M) | **bf16 safetensors** (~590 MB) + **fp32** (1,18 GB) | bf16 çıkarım için, fp32 ince ayar için |
| SFT (300M) | **bf16 safetensors** (~590 MB) | fp32 kopya arşivde kalır |

- SFT, base'in **fp32** dosyasından başlar (bf16'dan değil).
- int8 dosyası kaydedilmez; `--precision int8` yüklerken oluşturur. bf16 dosya CPU'da fp32'ye
  çevrilerek çalışır.
- Base yayınından önce: dışa aktarmaya bf16 safetensors seçeneği; fp32 ve bf16 BPB farkı ölçülüp
  model kartına yazılır.

### Çıkarım
- KV önbelleği (~25 MB, tam bağlam), konvolüsyon durum önbelleği, ön doldurma, akışlı UTF-8 çözme,
  fp16 / int8 / int4, `torch.compile` + CUDA graphs.
- Ayrıntılar: [docs/cikarim.md](docs/kullanim/cikarim.md)

### Lisans
- Kod ve ağırlıklar: Apache 2.0.
- Veri atıfları `ATTRIBUTION.md` dosyasında tutulacak.

## Aşamalar

- [x] 0. Tasarım: veri setleri, girdi, mimari, eğitim (`docs/`)
- [x] 1. Kod: bayt girdisi, veri hattı, model, eğitim, değerlendirme
- [x] 2. Pilot (Mozaik-20M): yalnızca bayt + 16×, ~2 GB veri, 1 × L4 ile, `scripts/pilot/` betikleriyle ([docs/pilot.md](docs/egitim/pilot.md))
- [ ] 3. Ön eğitim (Mozaik-300M)
- [ ] 4. SFT: iki dilli sohbet
- [ ] 5. Karşılaştırma ve rapor: BPB, hız, testler, sohbet kalitesi
- [ ] 6. Yayın: Hugging Face, GitHub, demo

## Kod aşamaları

Her aşama kendi testleriyle biter. Sürüm, aşama tamamlanınca yükseltilir.

| # | Aşama | Konum | Sürüm | Bitti sayılması için | Durum |
|---:|---|---|---|---|:-:|
| 1 | Bayt girdisi: `encode`/`decode`, özel tokenler, sohbet şablonu, blok hizalaması | `src/mozaik/tokenizer/` | 0.2.0 | Kayıpsızlık ve hizalama testleri geçer | Tamam |
| 2 | Veri hattı: akışla okuma, temizlik, tekrar ayıklama, `uint8` dosyalar + dizin, veri yükleyici | `src/mozaik/data/`, `scripts/data/download.py`, `scripts/data/process.py` | 0.3.0 | ~2 GB pilot verisi hazır | Kısmen: kod hazır, veri hazırlanacak |
| 3 | Model: katmanlar, iki aşamalı encoder, global transformer, iki aşamalı decoder | `src/mozaik/model/` | 0.4.0 | Şekil, parametre ve nedensellik testleri geçer | Tamam |
| 4 | Eğitim döngüsü: DDP, fp16 + GradScaler, WSD, checkpoint, tqdm, ara örnek çıktılar | `src/mozaik/train/`, `scripts/{pilot,base,sft}/train.py`, `configs/` | 0.5.0 | Tek GPU'da minik eğitimde kayıp düşer; checkpoint'ten devam çalışır | Tamam: CPU'da doğrulandı |
| 5 | Çıkarım: KV ve konvolüsyon önbelleği, örnekleme, akışlı UTF-8, sohbet | `src/mozaik/inference/`, `scripts/{pilot,base}/generate.py`, `scripts/sft/chat.py` | 0.6.0 | Önbellekli üretim = önbelleksiz forward; pilot model metin üretir | Kısmen: eşdeğerlik doğrulandı, pilot bekleniyor |
| 6 | Değerlendirme: dil ve kaynak bazında BPB, TR/EN testler, sohbet seti | `src/mozaik/eval/`, `scripts/{pilot,base,sft}/evaluate.py` | 0.7.0 | Pilot modeli uçtan uca değerlendirilir | Kısmen: kod hazır, pilot bekleniyor |
| 7 | Pilot (Mozaik-20M, bayt + 16×): uçtan uca deneme, ara örnek çıktılar | `configs/pilot.toml`, `notebooks/pilot_train.ipynb`, `scripts/pilot/` (1 × L4) | 0.8.0 | [docs/pilot.md](docs/egitim/pilot.md) kontrol listesi tamam | Kısmen: betikler hazır, çalıştırılacak |
| 8 | Tam veri ve ön eğitim (Mozaik-300M, ~26,7B bayt) | `configs/mozaik-300m-base.toml`, `scripts/base/`, `scripts/bash/base.sh`, `notebooks/base_train.ipynb` | 0.9.0 | Eğitim biter, BPB raporlanır | Bekliyor |
| 9 | SFT: sohbet verisi, kimlik seti, sohbet eğitimi | `configs/mozaik-300m-sft.toml`, `scripts/sft/`, `scripts/bash/sft.sh`, `notebooks/sft_train.ipynb` | 0.10.0 | İki dilde sohbet örnekleri | Bekliyor |
| 10 | Yayın: model kartı, `ATTRIBUTION.md`, Hugging Face, demo | kök dizin | 1.0.0 | Model yayında | Bekliyor |

- 3. ve 4. aşamalar 2. aşamayla paralel yürüyebilir (model sahte veriyle test edilir).
- 2. aşamanın pilot verisi 7. aşamadan önce hazır olmalı.
- Tüm veri (8. aşama), pilot sonuçları alınmadan hazırlanmaz.

## Ertelenen fikirler
- Hece sınırlı bayt blokları: blokları sabit 16 bayt yerine hece/kelime sınırlarında kesmek
- MTP (çıkarım hızı)
- MoE (global transformer'ın MLP katmanlarında)
- SSM / hibrit O(n) mimari
- Difüzyon modeli

## Açık sorular
- Bayt düzeyinde aktivasyon belleği seçilecek GPU'ya sığıyor mu (gerekirse gradient checkpointing)
- Vikipedi, FinePDFs-Edu ve Wikisource'un gerçek Türkçe boyutları
- Tokenize çıktı (~24,4 GB) nerede saklanacak (Drive'ın ücretsiz alanını aşıyor)
