# AGENTS.md

Mozaik üzerinde çalışan ajanlar için kurallar.

## Kurallar

1. **Branch:** Doğrudan `main`'de geliştir. Kullanıcı "ayrı bir branch'ten geliştir" derse
   ayrı branch aç; iş bitince `main`'e merge et ve branch'i sil.
2. **Commit:** Anlamlı bir iş bitince commit at ve pushla. Mesajlar kısa ve Türkçe.
3. **Test ve lint:** Kod değişince `ruff check .`, `ruff format --check .` ve `pytest` çalıştır;
   commit'ten önce hepsi geçmeli. Yeni koda test yaz.
4. **Sürüm:** `pyproject.toml` sürümünü anlamsal sürümlemeyle güncelle (özellik → minor,
   düzeltme → patch); `src/mozaik/__init__.py` içindeki `__version__` ile aynı tut.
   Yeni bağımlılığı `pyproject.toml`'a ekle.
5. **Belgeler ve raporlar:** `docs/` altındaki tüm `.md` dosyaları, `reports/` raporları ve
   `README.md` projenin güncel durumuyla (mimari, parametre sayıları, ayarlar, kullanım) her zaman
   uyumlu olmalı; kod veya davranış değişince ilgili belgeleri de güncelle. Kararları
   `DEVLOG.md`'ye tarihiyle yaz, aşamaları `PLAN.md`'de işaretle.
6. **Modüler yapı:** Her sorumluluk kendi alt paketinde (`src/mozaik/<alan>/`) ve kendi
   belgesinde olsun.
7. **Bu dosya:** AGENTS.md'yi kısa ve net tut. Ayrıntılar `docs/`'a gider.
8. **Dil:** `.md` belgeleri ve raporlar **Türkçe**; kod, dosya ve modül adları, betik seçenekleri,
   değişken adları, docstring'ler ve kod yorumları **İngilizce**. Commit mesajları Türkçe.
   İstisna: `README.en.md` İngilizcedir; `README.md` değişince onu da güncelle.

## Komutlar

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest
```

## Tasarım ilkeleri

- Girdi UTF-8 baytları, kayıpsız: `decode(encode(metin)) == metin`.
- Nedensellik: hiçbir bileşen tahmin edeceği baytları görmez.
- Bloklar varsayılan olarak kelime sınırlı (24 konumluk yuva, en az 16 doluysa boşlukta kapanır);
  sabit modda 16 bayt (4 × 4). Belgeler ve sohbet mesajları blok sınırında başlar.
- Uzun süren işlemler tqdm ile ilerleme ve kalan süre gösterir.

Proje yapısı ve geliştirme akışı: [docs/gelistirme/gelistirme.md](docs/gelistirme/gelistirme.md)
