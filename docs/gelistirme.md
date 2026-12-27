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

## Betikler ve ilerleme göstergesi

Proje `scripts/` klasöründeki betiklerle çalıştırılır:

```bash
python scripts/veri_hazirla.py --help
```

Betikler yalnızca `seslem` paketini çağıran ince sarmalayıcılardır; mantık `src/seslem/` altında
kalır, böylece test edilebilir.

**Uzun süren her işlem tqdm ile ilerleme gösterir.** Çubuk şunları göstermelidir:

| Bilgi | Örnek |
|---|---|
| Yüzde ve çubuk | `62%|██████▏   |` |
| İşlenen / toplam | `3,1B/5,0B hece` |
| Geçen ve kalan süre | `[12:04<07:23]` |
| Hız | `4,3M hece/s` |

Kurallar:

- Toplam biliniyorsa `total=` verilir, böylece kalan süre hesaplanır. Akışla okunan veride
  toplam, hedef boyut (ör. hedef hece sayısı) olarak verilir.
- Birim anlamlı seçilir: `unit="hece"`, `unit="belge"`, `unit="adım"`; büyük sayılar için
  `unit_scale=True`.
- İç içe işlemlerde (ör. kaynak → belge) dış çubuk kaynakları, iç çubuk belgeleri sayar
  (`position=`, `leave=False`).
- Çok süreçli işlerde ilerleme tek bir ana çubukta toplanır.
- Eğitimde çubuk yalnızca ana süreçte (rank 0) gösterilir; adım, kayıp ve öğrenme oranı
  `set_postfix` ile çubuğa yazılır.
- Çıktı bir dosyaya yönlendirildiğinde (`--sessiz` ya da terminal değilse) çubuk kapatılır,
  ilerleme belirli aralıklarla tek satır olarak yazılır.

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

`tqdm`, ilk betikle birlikte temel bağımlılıklara eklenecek.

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
├── scripts/         # komut satırı betikleri (çalıştırma noktası)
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
