# Geliştirme

## Kurulum

```bash
git clone https://github.com/nulyx/seslem
cd seslem
pip install -e ".[dev]"          # geliştirme araçları
pip install -e ".[dev,train]"    # eğitim için PyTorch ve datasets ile
```

## Test ve lint

```bash
ruff check .
ruff format --check .
pytest
```

Commit atmadan önce üçü de geçmelidir.

## Sürümleme

Anlamsal sürümleme kullanılır:

- Yeni özellik → minor (`0.1.0` → `0.2.0`)
- Düzeltme → patch (`0.1.0` → `0.1.1`)

Sürüm iki yerde tutulur ve aynı olmalıdır (bir test bunu kontrol eder):

- `pyproject.toml` → `[project] version`
- `src/seslem/__init__.py` → `__version__`

## Bağımlılıklar

| Grup | İçerik | Ne zaman |
|---|---|---|
| (temel) | numpy | her zaman |
| `train` | torch, datasets | model ve eğitim |
| `dev` | pytest, ruff | geliştirme |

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

## Katkı akışı

1. Doğrudan `main`'de çalışın. Riskli deneyler için ayrı bir branch açıp iş bitince `main`'e
   merge edin ve branch'i silin.
2. Kodu ilgili alt pakete (`src/seslem/<alan>/`) ekleyin; testini `tests/` altına yazın.
3. Davranış değiştiyse `docs/` ve gerekirse `README.md`'yi güncelleyin.
4. Önemli kararları `DEVLOG.md`'ye yazın, `PLAN.md`'deki aşamayı işaretleyin.
5. Test ve lint geçince commit atıp pushlayın.

Kuralların tamamı: [AGENTS.md](../AGENTS.md)
