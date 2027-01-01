# Mozaik Belgeleri

## Tasarım (`tasarim/`)

| Belge | İçerik |
|---|---|
| [veri.md](tasarim/veri.md) | Ön eğitim ve sohbet (SFT) veri setleri, lisanslar, karışım oranları |
| [tokenizer.md](tasarim/tokenizer.md) | Bayt girdisi: özel tokenler, blok hizalaması, sohbet şablonu |
| [mimari.md](tasarim/mimari.md) | Model mimarisi, parametre ve işlem hesabı, nedensellik, üretim |

## Eğitim (`egitim/`)

| Belge | İçerik |
|---|---|
| [optimizasyon.md](egitim/optimizasyon.md) | Sürüm geçişi, düşük RAM ile hazırlık, eğitim profilleri ve veri bütünlüğü |
| [pilot.md](egitim/pilot.md) | Mozaik-20M pilotu: amaç, veri, ayarlar, betikler, kontrol listesi |
| [egitim.md](egitim/egitim.md) | Donanım, ön eğitim ve SFT, ara örnek çıktılar, süre |
| [yapilandirma.md](egitim/yapilandirma.md) | `configs/*.toml`: model ve eğitim ayarları, `extends`, `"auto"` değerler |

## Kullanım (`kullanim/`)

| Belge | İçerik |
|---|---|
| [betikler.md](kullanim/betikler.md) | `scripts/` betikleri: klasörler, seçenekler, örnekler, çıktılar |
| [cikarim.md](kullanim/cikarim.md) | Üretim, KV ve konvolüsyon önbelleği, niceleme, örnekleme |
| [degerlendirme.md](kullanim/degerlendirme.md) | BPB, testler, sohbet örnekleri, rapor |
| [demo.md](kullanim/demo.md) | Tarayıcıda deneme sayfası (Gradio): pilot ve base ile tamamlama, SFT ile sohbet |

## Geliştirme (`gelistirme/`)

| Belge | İçerik |
|---|---|
| [gelistirme.md](gelistirme/gelistirme.md) | Kurulum, test, lint, sürümleme, proje yapısı ve katkı akışı |

Plan ve ilerleme için kök dizindeki [PLAN.md](../PLAN.md) ve [DEVLOG.md](../DEVLOG.md) dosyalarına bakın.
