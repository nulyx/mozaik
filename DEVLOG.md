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

**Sonraki adım**
- Hece tokenizer'ı: heceleme kuralları, sözlük, harf ve bayt yedeği, kayıpsız geri kurma testleri.
