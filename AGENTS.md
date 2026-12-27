# AGENTS.md

Bu dosya, Seslem üzerinde çalışan yapay zekâ ajanları ve katkıcılar için kuralları içerir.

## Kurallar

1. **Commit ve push:** Anlamlı bir iş birimi tamamlandığında (bir özellik, bir düzeltme, bir belge
   güncellemesi) commit at ve pushla. Commit mesajları kısa, Türkçe ve ne yapıldığını anlatan
   biçimde olsun. Doğrudan `main`'e değil, bir özellik branch'ine pushla.
2. **Test ve lint:** Kod değiştiğinde `ruff check .`, `ruff format --check .` ve `pytest`
   çalıştır. Commit atmadan önce hepsi geçmeli. Yeni kod için test yaz.
3. **Sürüm:** `pyproject.toml` içindeki sürümü anlamsal sürümlemeye göre güncelle
   (yeni özellik → minor, düzeltme → patch). Sürüm `src/seslem/__init__.py` içindeki
   `__version__` ile aynı olmalı. Yeni bağımlılık eklendiğinde `pyproject.toml`'u güncelle.
4. **Belgeler:** Davranışı, mimariyi ya da kullanımı değiştiren her değişiklikte `docs/`
   altındaki ilgili belgeyi, gerekirse `README.md`'yi güncelle. Önemli kararları ve
   ilerlemeyi `DEVLOG.md`'ye tarihiyle yaz; aşama durumunu `PLAN.md`'de işaretle.
5. **Modüler yapı:** Kod ve belgeleri modüler, klasörlü bir yapıda tut. Her sorumluluk kendi
   alt paketinde olsun; tek bir dosyada birden fazla iş yapma. Yeni bir alan açıldığında yeni
   bir alt paket ya da belge oluştur.

## Proje yapısı

```
seslem/
├── src/seslem/
│   ├── tokenizer/   # heceleme, sözlük, harf ve bayt yedeği
│   ├── data/        # indirme, temizleme, tokenize etme, blok hizalaması
│   ├── model/       # CNN encoder, global transformer, yerel decoder
│   ├── train/       # eğitim döngüsü, checkpoint'ler
│   └── eval/        # BPB ve Türkçe testler
├── tests/           # pytest testleri (paket yapısını izler)
├── notebooks/       # Colab notebook'ları
├── docs/            # mimari ve tasarım belgeleri
├── PLAN.md          # plan ve aşamalar
└── DEVLOG.md        # geliştirme günlüğü
```

## Komutlar

```bash
pip install -e ".[dev]"     # geliştirme kurulumu
ruff check . && ruff format --check .
pytest
```

## Tasarım ilkeleri

- Tokenizer kayıpsız olmalı: `decode(encode(metin)) == metin` her zaman sağlanmalı.
- Nedensellik bozulmamalı: hiçbir bileşen tahmin edeceği heceleri görmemeli.
- Bloklar 8 hecedir; belgeler ve sohbet mesajları blok sınırında başlar.
