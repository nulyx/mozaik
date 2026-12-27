# Geliştirme Günlüğü

## 2026-12-27 — Proje başlangıcı

**Kararlar**
- Sıfırdan eğitim; hazır model ince ayarı yerine. Hedef CV ve hobi.
- Tokenizer hece tabanlı. Saf hece seçildi (hece + BPE değil).
- Bilinmeyen heceler harflere, bilinmeyen karakterler baytlara bölünecek.
- Mimari hiyerarşik: hece → nedensel CNN (8×) → global transformer → yerel decoder.
- Yerel decoder'da öğrenilen upsample yok; blok özeti doğrudan hece gömmelerine ekleniyor (MegaByte benzeri).
- Model boyutu ~300M (global ~270M, yerel ~20M). MoE yok.
- Bağlam: 8.192 hece = 1.024 blok.
- Ad: Seslem. Lisans: Apache 2.0.

**Neden**
- Hecenin dizi uzunluğu sorunu (kelime başına ~3,2 token) CNN sıkıştırmasıyla çözülüyor.
- Global transformer 8 hecede bir çalıştığı için ~300M kapasite, ~55M'lik bir modelin maliyetine eğitiliyor.
- Kısıt işlem değil veri; MoE bu yüzden ertelendi.

### Proje altyapısı (v0.1.0)
- `AGENTS.md`: commit/push, test/lint, sürümleme, belge ve modüler yapı kuralları.
- `pyproject.toml`: paket `seslem`, hatchling; `train` (torch, datasets) ve `dev` (pytest, ruff) grupları.
- Kod `src/seslem/` altında alt paketlere ayrıldı: tokenizer, data, model, train, eval.
- `tests/`, `notebooks/`, `docs/gelistirme.md` eklendi.
- Sürüm tutarlılığı testi: `pyproject.toml` ile `__version__` aynı olmalı.

### Tasarım belgeleri
- `docs/veri.md`: Ön eğitim ve SFT veri setleri sayfalarından doğrulandı (bağlantı, lisans, boyut).
  - Ana kaynak FineWeb2-HQ `tur_Latn` (FineWeb-2'nin en iyi %10'u); FineWeb-2 Türkçe ~41,9 milyar kelime.
  - SFT: aya_dataset (Türkçe), everyday-conversations-tur, Marul-SFT-TR, turkish-chat-max-25k vb.
  - `lavoir-dialogues-tr` elendi (sınıflandırma verisi). `tohum-tr-talimat` ve `Turkce-Atlas-Instruct`
    lisans/kişisel veri uyarıları nedeniyle isteğe bağlı.
- `docs/tokenizer.md`: Boşluk için `▁` öneki varsayılan seçildi (ayrı token ~%30 daha uzun dizi).
  Türkçeye özel küçük/büyük harf dönüşümü ve doğrulamalı kodlama. Heceleme kuralı 18 örnekte TDK ile uyumlu.
  - Bulgu: Sabit tokenler (özel, bayt, rakam, harf, noktalama) ~410 yer tutuyor. 1.024'lük sözlükte
    hecelere ~610 yer kalıyor; pilotta 2.048 ve 4.096 karşılaştırılacak.
- `docs/mimari.md`: Ayrıntılı tasarım. Encoder ve decoder ConvNeXt benzeri (derinlemesine causal
  konvolüsyon + SwiGLU). Global transformer çıktısı bir blok kaydırılıyor. Parametreler hesaplandı:
  Seslem-300M = 293,95M, Seslem-20M = 21,51M; hece başına işlem ~53M / ~5,7M.

### İndirme planı
- Veri setleri tam indirilmeyecek; Türkçe alt kümeler akışla okunup hedefe ulaşınca durulacak.
- 20B hece için ~40 GB ham metin, ~18–20 GB indirme; çıktı `uint16` ~40 GB. Pilot ~1 GB.
- Ham metin saklanmayacak; doğrudan tokenize edilip parçalara yazılacak.

**Sonraki adım**
- Hece tokenizer'ı: heceleme kuralları, sözlük, harf ve bayt yedeği, kayıpsız geri kurma testleri.
