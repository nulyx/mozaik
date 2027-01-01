# Geliştirme

## Kurulum

```bash
git clone https://github.com/nulyx/mozaik
cd mozaik
pip install -e ".[dev]"          # PyTorch and dev tools
pip install -e ".[dev,data]"     # + datasets, to download the training data
pip install -e ".[dev,data,demo]"  # + gradio: the demo tests run only with it (as in CI)
```

## Test ve lint

```bash
ruff check .
ruff format --check .
pytest
```

Commit atmadan önce üçü de geçmelidir. CI (`.github/workflows/ci.yml`) `dev`, `data` ve `demo`
paketleriyle kurar; gradio yoksa demo testleri atlanır ve demo test edilmemiş olur.

### GitHub Actions

`.github/workflows/ci.yml` her `main` push'unda ve pull request'te çalışır:

- **lint:** `ruff check .` ve `ruff format --check .`
- **test:** Python 3.11 ve 3.12'de, CPU sürümü PyTorch ile `pytest` (~3–5 dakika). Testler GPU ya da
  ağ gerektirmez; betikler de küçük modelle uçtan uca çalıştırılır.

Durum README'deki **testler** rozetinde görünür; elle çalıştırmak için Actions sekmesinden
*Run workflow* kullanılabilir.

## Betikler ve ilerleme göstergesi

Proje `scripts/` klasöründeki betiklerle çalıştırılır:

```bash
python scripts/data/download.py --help
```

Tüm betiklerin ayrıntıları: [betikler.md](../kullanim/betikler.md). Betikler yalnızca `mozaik` paketini çağıran ince sarmalayıcılardır; mantık `src/mozaik/` altında
kalır, böylece test edilebilir.

**Uzun süren her işlem tqdm ile ilerleme gösterir.** Çubuk şunları göstermelidir:

| Bilgi | Örnek |
|---|---|
| Yüzde ve çubuk | `62%|██████▏   |` |
| İşlenen / toplam | `3,1G/5,0G bayt` |
| Geçen ve kalan süre | `[12:04<07:23]` |
| Hız | `9,1M bayt/s` |

Kurallar:

- Toplam biliniyorsa `total=` verilir, böylece kalan süre hesaplanır. Akışla okunan veride
  toplam, hedef boyut (ör. hedef bayt sayısı) olarak verilir.
- Birim anlamlı seçilir: `unit="B"`, `unit="doc"`, `unit="step"`; büyük sayılar için
  `unit_scale=True`.
- İç içe işlemlerde (ör. kaynak → belge) dış çubuk kaynakları, iç çubuk belgeleri sayar
  (`position=`, `leave=False`).
- Çok süreçli işlerde ilerleme tek bir ana çubukta toplanır. Çubuk alt süreçte çizilmez:
  alt süreçte tqdm notebook'ta olduğunu bilmez, çıktısı düz akış sayılır ve çubuk 30 saniyede
  bir yazılır. Alt süreç ilerlemeyi bildirir (ör. ortak bellekte bir sayaç), çubuğu ana süreç
  çizer. Ön eğitim indirmesinde her kaynak kendi sürecinde iner; kaynak çubuğu ana süreçte
  yarım saniyede bir sayaçtan güncellenir. Hata satırlarını da ana süreç yazar. Durdurulunca
  ana süreç alt süreci kendisi kapatır: notebook durdurma sinyalini yalnızca çekirdeğe
  gönderebilir, alt süreci beklemek kaynağın sonuna kadar beklemek olur.
- Eğitimde çubuk yalnızca ana süreçte (rank 0) gösterilir; adım, kayıp ve öğrenme oranı
  `set_postfix` ile çubuğa yazılır.
- Çubuklar `tqdm.auto` yerine `mozaik.progress.tqdm` ile açılır. Terminalde ve notebook
  çekirdeğinde (Colab'da `%run`) çubuk yerinde güncellenir. Çıktı düz bir akışa gidiyorsa
  (Colab'da `!python`, log dosyası, CI) her güncelleme yeni satır olacağı için çubuk en fazla
  30 saniyede bir yazılır. `--quiet` çubukları tamamen kapatır.
- `set_postfix` her adımda çağrılıyorsa `refresh=False` verilir; yoksa aralık ayarı atlanır.
- Colab notebook'larında betikler `!python` ile değil `%run` ile çalıştırılır.
- Alt süreç açan kod bağlamını `mozaik.data.parallel.process_context()` ile alır. `%run` aynı
  betiği ikinci kez çalıştırınca `__main__` modülünün `__spec__`'i silinir; bu yardımcı onu geri
  koyar, yoksa süreç başlatmak `AttributeError` verir.
- Notebook'ların `%run` ile çalıştırdığı betiklerin `main`'i `mozaik.cli.stop_cleanly` ile sarılır:
  Ctrl+C / ■ yakalanır, bellek bırakılır (GPU önbelleği dahil) ve betik 130 koduyla çıkar.
  Yakalanmayan bir durdurmanın hata kaydı, kesilen fonksiyonların değişkenlerini çekirdekte tutar.
- Notebook'ların markdown hücrelerinde "yaklaşık" işareti `\~` olarak yazılır: Colab iki `~` arasındaki
  metni üstü çizili gösterir ("~2 GB … (~4 GB)"). Satır içi kod (`` `~` ``) etkilenmez;
  `tests/test_notebooks.py` bunu denetler.

## Sürümleme

Anlamsal sürümleme kullanılır:

- Yeni özellik → minor (`0.1.0` → `0.2.0`)
- Düzeltme → patch (`0.1.0` → `0.1.1`)

Sürüm iki yerde tutulur ve aynı olmalıdır (bir test bunu kontrol eder):

- `pyproject.toml` → `[project] version`
- `src/mozaik/__init__.py` → `__version__`

## Bağımlılıklar

| Grup | İçerik | Ne zaman |
|---|---|---|
| (temel) | numpy, tqdm, torch | her zaman |
| `data` | datasets | veri seti indirme |
| `hf` | huggingface_hub | Hugging Face'ten model indirme |
| `demo` | gradio, huggingface_hub | tarayıcıda demo sayfası |
| `dev` | pytest, ruff, matplotlib | geliştirme (grafik testleri dahil) |

Eğitim grafikleri için `matplotlib` isteğe bağlıdır; yoksa grafik atlanır. `dev` grubu onu kurar,
böylece grafik testleri de çizim yapar.

## Proje yapısı

```
mozaik/
├── src/mozaik/
│   ├── tokenizer/   # bayt girdisi, özel tokenler, sohbet şablonu
│   ├── data/        # indirme, temizleme, bayt dosyaları, blok hizalaması
│   ├── model/       # iki aşamalı encoder, global transformer, iki aşamalı decoder
│   ├── train/       # eğitim döngüsü, checkpoint'ler, ara örnek çıktılar
│   ├── eval/        # BPB, Türkçe ve İngilizce testler
│   ├── inference/   # önbellekli üretim, örnekleme, sohbet
│   └── demo/        # tarayıcıda deneme sayfası (Gradio)
├── tests/           # pytest testleri (paket yapısını izler)
├── configs/         # model ve eğitim yapılandırmaları (TOML)
├── notebooks/       # Colab: pilot, base ve SFT eğitimi (betikleri çalıştırır)
├── scripts/         # komut satırı betikleri (çalıştırma noktası)
│   ├── data/  pilot/  base/  sft/   (her model: train, evaluate, generate/chat)
│   ├── demo/        # app.py: Gradio demo sayfası
│   └── bash/        # pilot.sh, base.sh, sft.sh: her şey tek komutla
├── docs/            # Türkçe belgeler
│   ├── tasarim/     # veri, bayt girdisi, mimari
│   ├── egitim/      # ön eğitim, SFT, pilot
│   ├── kullanim/    # betikler, çıkarım, değerlendirme
│   ├── gelistirme/  # bu belge
│   └── assets/      # logo ve görseller (diyagramların İngilizcesi: *.en.svg)
├── PLAN.md          # plan ve aşamalar
└── DEVLOG.md        # geliştirme günlüğü
```

## Katkı akışı

1. Doğrudan `main`'de çalışın. Riskli deneyler için ayrı bir branch açıp iş bitince `main`'e
   merge edin ve branch'i silin.
2. Kodu ilgili alt pakete (`src/mozaik/<alan>/`) ekleyin; testini `tests/` altına yazın.
3. Davranış değiştiyse `docs/` ve gerekirse `README.md`'yi güncelleyin.
4. Önemli kararları `DEVLOG.md`'ye yazın, `PLAN.md`'deki aşamayı işaretleyin.
5. Test ve lint geçince commit atıp pushlayın.

Kuralların tamamı: [AGENTS.md](../../AGENTS.md)
