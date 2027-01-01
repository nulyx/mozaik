<div align="center">

<img src="docs/assets/logo.svg" alt="Mozaik" width="460">

<br>

### Baytları parça parça birleştiren iki dilli dil modeli

*Sıfırdan eğitilen, bayt tabanlı, hiyerarşik bir Türkçe–İngilizce LLM*

**Türkçe** · [English](README.en.md)

<br>

![Durum](https://img.shields.io/badge/durum-geliştirme-orange?style=for-the-badge)
![Sürüm](https://img.shields.io/badge/sürüm-0.9.0-blue?style=for-the-badge)
[![CI](https://img.shields.io/github/actions/workflow/status/nulyx/mozaik/ci.yml?branch=main&label=testler&style=for-the-badge)](https://github.com/nulyx/mozaik/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Lisans](https://img.shields.io/badge/lisans-Apache_2.0-green?style=for-the-badge)

![Parametre](https://img.shields.io/badge/parametre-~150M-8A2BE2?style=flat-square)
![Girdi](https://img.shields.io/badge/girdi-UTF--8_bayt-455a64?style=flat-square)
![Bağlam](https://img.shields.io/badge/bağlam-1.024_blok_·_~20K_bayt-ff69b4?style=flat-square)
![Blok](https://img.shields.io/badge/blok-kelime_sınırlı_≤24_bayt_·_sabit_16-00bcd4?style=flat-square)
![Dil](https://img.shields.io/badge/dil-Türkçe_%2B_English-e30a17?style=flat-square)
![Veri](https://img.shields.io/badge/veri-~13,5B_bayt-ffa000?style=flat-square)
![Pilot](https://img.shields.io/badge/pilot-1×L4-76B900?style=flat-square&logo=nvidia&logoColor=white)

</div>

---

**0.9.0** · Kaynaklar bayt bütçesine göre örneklenir. Eğitim, süreç başına belge
konumlarını kaydeder. İndirme parçalıdır ve eski ham dosyalar okunabilir.
[Geçiş, düşük RAM ayarları ve deneysel seçenekler](docs/egitim/optimizasyon.md)

## <img src="docs/assets/ikonlar/nedir.svg" width="26" height="26" alt=""> Mozaik nedir?

**Mozaik**, küçük parçalardan büyük bir resim oluşturur. Bu model de metni en küçük
parçalarından, **UTF-8 baytlarından** okur ve onları adım adım birleştirerek anlam kurar.
**Sıfırdan eğitilir** ve **Türkçe ile İngilizceyi eşit ağırlıkta (%50 / %50)** konuşur.

Çoğu dil modeli metni bir tokenizer'la parçalara böler. Mozaik'in tokenizer'ı yoktur: baytlar
iki aşamada **kelime sınırlı bloklara** sıkıştırılır, böylece büyük model kısa bir blok dizisi
üzerinde çalışır. Varsayılan blok en çok 24 baytlık bir yuvadır ve en az 16 bayt dolduktan sonra
gelen ilk boşlukta kapanır (ortalama ~20 bayt, kelimeler blok başında açılır). İstenirse
**sabit mod** (`block_mode = "fixed"`) her bloğu tam 16 bayt (16 kat sıkıştırma) yapar.

> **Sonuç:** ~150M parametrelik kapasite, metin baytı başına yalnızca ~18,5M işlemle eğitilir
> (sabit 16 baytlık bloklarla ~152M parametre, ~18M işlem).

---

## <img src="docs/assets/ikonlar/mimari.svg" width="26" height="26" alt=""> Mimari

<p align="center">
<img src="docs/assets/mimari.svg" alt="Mozaik mimarisi: kelime sınırlı blokta en çok 24 baytlık bir yuva (boşlukta kapanır, kalanı dolgu) iki aşamada bir bloğa sıkıştırılır; sabit modda blok 16 bayttır. Global transformer bloklar üzerinde çalışır, çözücü baytları geri açar" width="100%">
</p>

**Kelime sınırlı bloklar (varsayılan, `block_mode = "word"`):**

| Düzey | Birim | Kabaca | Bağlamda |
|:--|:--|:--|--:|
| **Bayt** | 1 bayt | harf | 24.576 konum (~20.500 bayt) |
| **Birim** | 4 bayt | hece, kelime parçası | 6.144 |
| **Blok** | ≤ 24 baytlık yuva, boşlukta kapanır | ~3 kelime (ort. ~20 bayt) | 1.024 |

**Sabit bloklar (`block_mode = "fixed"`):** blok her zaman 16 bayt (4 birim, ~2,3 kelime);
bağlam 16.384 bayt = 4.096 birim = 1.024 blok.

| Parça | Görev | Parametre (kelime / sabit) |
|:--|:--|--:|
| **Encoder** | Baytları iki aşamada bloklara sıkıştırır | ~13M / ~12M |
| **Global transformer** | 1.024 blok üzerinde asıl düşünmeyi yapar | ~126M |
| **Yerel decoder** | Blokları birimlere ve baytlara açar | ~14M / ~13M |

Ayrıntılar: [docs/mimari.md](docs/tasarim/mimari.md) · Eğitim: [docs/egitim.md](docs/egitim/egitim.md) · Değerlendirme: [docs/degerlendirme.md](docs/kullanim/degerlendirme.md) · Çıkarım: [docs/cikarim.md](docs/kullanim/cikarim.md)

---

## <img src="docs/assets/ikonlar/bayt.svg" width="26" height="26" alt=""> Bayt girdisi

<p align="center">
<img src="docs/assets/bayt-girdisi.svg" alt="Bugün hava çok güzel: kelime sınırlı blokta boşluk bloğu kapatır, kalan yuva dolguyla tamamlanır ve sonraki kelime yeni bloğun başında açılır; sabit 16 baytlık blokta çok kelimesi iki bloğa bölünür" width="100%">
</p>

```
"Çiçek"  →  C3 87 · 69 · C3 A7 · 65 · 6B     (5 harf, 7 bayt)
"Hello"  →  48 · 65 · 6C · 6C · 6F           (5 harf, 5 bayt)
```

- **Tokenizer yok:** 256 bayt + birkaç özel token (sözlük 272)
- **Kayıpsız:** `decode(encode(metin)) == metin`
- **Evrensel:** Türkçe, İngilizce, emoji, kod; bilinmeyen token yok
- **İki dile eşit:** Dil seçimi, heceleme ya da sözlük kararı gerekmez
- **Kelime sınırlı bloklar:** Blok, en az 16 bayttan sonra gelen boşlukta kapanır; kalanı `<pad>`
  olur ve sonraki kelime yeni bloğun başında açılır. Kural yalnızca görülmüş baytlara bakar, üretimde
  dolgular kendiliğinden eklenir. Sabit modda bloklar tam 16 bayttır

Ayrıntılar: [docs/tokenizer.md](docs/tasarim/tokenizer.md) · Veri setleri: [docs/veri.md](docs/tasarim/veri.md)

---

## <img src="docs/assets/ikonlar/kullanim.svg" width="26" height="26" alt=""> Kullanım

Her model üç adımla hazırlanır: **veriyi indir → veriyi işle → eğit**. İndirme ve işleme ayrı
betiklerdir; işleme internet gerektirmez ve indirilen ham veriden istendiği kadar tekrarlanabilir.

### Tek komutla

İndirme, işleme, eğitim ve değerlendirmeyi sırayla yapan betikler:

```bash
bash scripts/bash/pilot.sh     # Mozaik-20M
bash scripts/bash/base.sh      # Mozaik-150M base (all GPUs of the machine via torchrun)
bash scripts/bash/sft.sh       # chat model from the base model
ROOT=/content/drive/MyDrive/mozaik bash scripts/bash/pilot.sh   # everything under Drive
```

Adım adım çalıştırmak için:

### Pilot: Mozaik-20M (1 × L4)

```bash
python scripts/data/download.py --target pilot   # 1. download → data/raw/pilot
python scripts/data/process.py  --target pilot   # 2. process  → data/pilot (~2 GB, 50% TR / 50% EN)
python scripts/pilot/train.py                    # 3. train    → checkpoints/pilot

python scripts/pilot/evaluate.py                 # report → reports/pilot.md
python scripts/pilot/generate.py                 # type your own prompts
```

Eğitmeden denemek için hazır model: **pilot v2** (24,12M, kelime sınırlı bloklar)
[Hugging Face](https://huggingface.co/bilgicoderteam/Mozaik-20M-Pilot-Base)'te ve [GitHub Releases](https://github.com/nulyx/mozaik/releases/tag/mozaik-20m-v2)'ta. Eski v1 pilot güncel kodla açılmaz;
dosyaları Hugging Face reposunun geçmişinde duruyor (`v0.8.29` / `37e8e7c` ile çalışır).
Doğrulama BPB'si: **2,077** (Türkçe 2,158 · İngilizce 1,866); ayrıntılar:
[docs/egitim/pilot.md](docs/egitim/pilot.md#sonuçlar-pilot-v2).

```bash
pip install -e ".[hf]"
hf download bilgicoderteam/Mozaik-20M-Pilot-Base mozaik-20m-base.pt --local-dir checkpoints/pilot
```

Tarayıcıda denemek için demo sayfası: pilot ve base ile metin tamamlama, sohbet modeliyle sohbet
(modeller Hugging Face'ten kendiliğinden iner):

```bash
pip install -e ".[demo]"
python scripts/demo/app.py       # http://127.0.0.1:7860 · --share: temporary public link
```

Ayrıntılar: [docs/kullanim/demo.md](docs/kullanim/demo.md)

### Base: Mozaik-150M

```bash
python scripts/data/download.py --target base    # 1. download → data/raw/base
python scripts/data/process.py  --target base    # 2. process  → data/base (~13.5 GB seen, 50% TR / 50% EN)
torchrun --nproc_per_node=<GPU sayısı> \
    scripts/base/train.py                        # 3. train    → checkpoints/base/mozaik-150m-base.pt

python scripts/base/evaluate.py                  # report → reports/base.md
python scripts/base/generate.py
```

### Sohbet (SFT): base modelden

```bash
python scripts/data/download.py --target sft     # 1. download → data/raw/sft
python scripts/data/process.py  --target sft     # 2. process  → data/sft (~50k conversations)
torchrun --nproc_per_node=4 scripts/sft/train.py \
    --base checkpoints/base/mozaik-150m-base.pt  # 3. train    → checkpoints/sft/mozaik-150m-chat.pt

python scripts/sft/evaluate.py                   # report → reports/sft.md
python scripts/sft/chat.py                       # chat with the model
```

### Colab: Google Drive'a kaydetmek

Kayıt yerleri argümanla verilir: ham veri `--raw-dir`, işlenmiş veri `--data-dir`, checkpoint'ler
`--checkpoint-dir`. Drive bağlanıp oraya yazılırsa oturum kapansa da hiçbir şey kaybolmaz:

```bash
D=/content/drive/MyDrive/mozaik
python scripts/data/download.py --target pilot --raw-dir $D/data/raw/pilot
python scripts/data/process.py  --target pilot --raw-dir $D/data/raw/pilot --data-dir $D/data/pilot
python scripts/pilot/train.py --data-dir $D/data/pilot --checkpoint-dir $D/checkpoints/pilot
```

Colab hücresinde bu komutları `python` yerine `%run` ile çalıştırın (ör.
`%run scripts/pilot/train.py --data-dir ...`); ilerleme çubukları böylece tek satırda güncellenir.

Hazır Colab notebook'ları: [`pilot_train`](notebooks/pilot_train.ipynb) ·
[`base_train`](notebooks/base_train.ipynb) · [`sft_train`](notebooks/sft_train.ipynb).

### Durdurmak ve devam etmek

Eğitim sırasında **`q`**'ya basın (Colab'da hücrenin ■ düğmesi, terminalde Ctrl+C da olur): son
tamamlanan adımın checkpoint'i kaydedilir ve eğitim düzgünce kapanır. Aynı komutu yeniden
çalıştırınca kaldığı yerden devam eder. Eğitim bitmeden de `evaluate.py` ve `generate.py`
`--checkpoint-dir` ile çalışır; final model yoksa son checkpoint (`last.pt` veya `latest.json` ile gösterilen dosya) kullanılır.

Eğitimde ilerleme çubuğu kalan süreyi ve canlı BPB'yi gösterir.

### Sunucuda (SSH) çalıştırmak

**tmux:** Komutları bir tmux oturumunda başlatın; SSH bağlantısı kopsa ya da terminal kapansa da
çalışmaya devam ederler, sonra aynı ekrana geri dönülür.

```bash
sudo apt install tmux              # if it is not installed
tmux new -s mozaik                 # new session named "mozaik"
bash scripts/bash/pilot.sh         # start the job inside it
```

| İşlem | Nasıl |
|---|---|
| Oturumdan ayrılmak (iş sürer) | `Ctrl+B`, sonra `D`; ardından SSH'den çıkılabilir |
| Geri dönmek | SSH ile bağlanıp `tmux attach -t mozaik` |
| Oturumları listelemek | `tmux ls` |
| Eski çıktıda gezinmek | `Ctrl+B`, sonra `[`; ok tuşları, çıkmak için `q` |
| Eğitimi durdurmak | Oturuma bağlanıp `q` (checkpoint kaydedilir) |

**Telefondan izlemek:** Telefona bir SSH uygulaması (ör. Termius) kurup sunucuya bağlanın ve
`tmux attach -t mozaik` yazın. `Ctrl` tuşu uygulamanın klavye üstündeki ek tuş sırasındadır.

**Veriyi bilgisayara indirmek (rsync):** Bilgisayarda çalıştırılır; kesilirse aynı komut kaldığı
yerden sürdürür.

```bash
rsync -avP kullanici@sunucu_ip:/yol/mozaik/data/pilot/ ./data/pilot/
```

Windows'ta rsync yoksa `scp -r kullanici@sunucu_ip:/yol/mozaik/data/pilot .` (kesilince baştan
başlar) ya da WinSCP gibi bir program kullanılabilir.

**Veriyi Google Drive'a göndermek (rclone):** Veriyi Colab'da kullanmak için bilgisayara indirmeden
doğrudan sunucudan Drive'a gönderin. Sunucuda bir kez `rclone config` ile Drive hesabı bağlanır:

```bash
rclone copy /yol/mozaik/data/base drive:mozaik/data/base -P
```

Tüm betikler ve seçenekler: [docs/kullanim/betikler.md](docs/kullanim/betikler.md) ·
Pilot: [docs/egitim/pilot.md](docs/egitim/pilot.md) · Ayarlar: [configs/](configs/)

Python'dan kullanım:

```python
from mozaik.inference import Generator

gen = Generator.load("checkpoints/pilot/mozaik-20m-base.pt")
print(gen.complete("Bir varmış bir yokmuş,", max_bytes=200))
```

KV önbelleği yalnızca bloklar için tutulduğundan tam bağlamda bile ~21 MB'tır.

---

## <img src="docs/assets/ikonlar/yol.svg" width="26" height="26" alt=""> Yol haritası

| | Aşama | Durum |
|:-:|:--|:-:|
| 0 | Tasarım: veri, girdi, mimari, eğitim | Tamamlandı |
| 1 | Kod: bayt girdisi, veri hattı, model, eğitim, çıkarım, değerlendirme, betikler | Tamamlandı |
| 2 | [Pilot](docs/egitim/pilot.md) (Mozaik-20M, bayt + kelime sınırlı bloklar; sabit 16 baytlık bloklarla karşılaştırma, ~2 GB, 1 × L4) | Kısmen: v2 eğitildi ve yayınlandı; değerlendirme ve sabit bloklu karşılaştırma bekleniyor |
| 3 | Ön eğitim: Mozaik-150M | Bekliyor |
| 4 | Sohbet eğitimi (SFT) | Bekliyor |
| 5 | Karşılaştırma ve rapor | Bekliyor |
| 6 | Hugging Face'te yayın ve demo | Bekliyor |

Tam plan: [PLAN.md](PLAN.md) · Günlük: [DEVLOG.md](DEVLOG.md)

---

## <img src="docs/assets/ikonlar/yapi.svg" width="26" height="26" alt=""> Proje yapısı

```
mozaik/
├── src/mozaik/
│   ├── tokenizer/   bayt girdisi, sohbet şablonu
│   ├── data/        veri hattı, blok hizalaması
│   ├── model/       encoder, transformer, decoder
│   ├── train/       eğitim döngüsü
│   ├── eval/        değerlendirme
│   ├── inference/   üretim, KV önbelleği
│   └── demo/        tarayıcıda deneme (Gradio)
├── tests/
├── configs/      model ve eğitim ayarları (TOML)
├── scripts/      data · pilot · base · sft · demo · bash (tek komut)
├── notebooks/    Colab: pilot, base ve SFT eğitimi
└── docs/         tasarim · egitim · kullanim · gelistirme
```

---

## <img src="docs/assets/ikonlar/kurulum.svg" width="26" height="26" alt=""> Kurulum

```bash
git clone https://github.com/nulyx/mozaik
cd mozaik
pip install -e .                 # model, training, inference (with PyTorch)
pip install -e ".[data]"         # + datasets, to download the training data
pip install -e ".[hf]"           # + huggingface_hub, to download models from Hugging Face
pip install -e ".[demo]"         # + gradio, for the browser demo
pip install -e ".[dev]"          # + development tools
```

```bash
ruff check . && ruff format --check .   # lint
pytest                                  # tests
```

Geliştirme rehberi: [docs/gelistirme.md](docs/gelistirme/gelistirme.md) · Ajan kuralları: [AGENTS.md](AGENTS.md)

---

## <img src="docs/assets/ikonlar/tesekkur.svg" width="26" height="26" alt=""> Teşekkür

- **MegaByte** ve **Byte Latent Transformer** (Meta): Bayt tabanlı, hiyerarşik model fikri.
- **Hourglass Transformer**: Kademeli sıkıştırma.
- **FineWeb2, FineWeb-Edu** (Hugging Face) ve **turkish-nlp-suite**: Ön eğitim verisi.

---

<div align="center">

**Apache 2.0** ile lisanslanmıştır · parça parça, bayt bayt

</div>
