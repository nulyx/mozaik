# Betikler

Mozaik, `scripts/` klasöründeki komut satırı betikleriyle çalıştırılır. Betikler modele göre
klasörlenmiştir: veri, pilot, base ve sohbet (SFT). Her betik yalnızca `mozaik.cli` içindeki ortak
kodu çağıran birkaç satırlık bir dosyadır; pilot, base ve SFT **aynı eğitim, değerlendirme ve üretim
koduyla** çalışır, farkı yalnızca yapılandırma dosyası belirler ([yapilandirma.md](../egitim/yapilandirma.md)).

```
scripts/
├── data/    download.py  process.py                 1. veri indirme · 2. veri işleme
├── pilot/   train.py  evaluate.py  generate.py      Mozaik-20M · configs/pilot.toml
├── base/    train.py  evaluate.py  generate.py      Mozaik-150M · configs/mozaik-150m-base.toml
├── sft/     train.py  evaluate.py  chat.py          Mozaik-150M sohbet · configs/mozaik-150m-sft.toml
├── demo/    app.py                                tarayıcıda deneme (Gradio) · demo.md
└── bash/    pilot.sh  base.sh  sft.sh              hepsi tek komutla
```

## Genel akış

```
data/download.py → data/process.py --target pilot → pilot/train.py → pilot/evaluate.py → pilot/generate.py
data/download.py → data/process.py --target base  → base/train.py  → base/evaluate.py  → base/generate.py
data/download.py → data/process.py --target sft   → sft/train.py (base modelden) → sft/evaluate.py → sft/chat.py
```

| Betik | Görev | Belge |
|---|---|---|
| `data/download.py` | 1. adım: kaynakları Hugging Face'ten akışla indirip ham dosyalara yazar | [veri.md](../tasarim/veri.md) |
| `data/process.py` | 2. adım: ham veriyi temizler, tekrarları ayıklar, train/val ayırır, eğitim dosyalarını yazar | [veri.md](../tasarim/veri.md) |
| `pilot/train.py` | Pilot eğitimi | [pilot.md](../egitim/pilot.md) |
| `pilot/evaluate.py` | Pilot değerlendirmesi: BPB, testler, örnek metinler, hız, rapor | [degerlendirme.md](degerlendirme.md) |
| `pilot/generate.py` | Pilot ile metin tamamlama; istemi biz yazarız | [cikarim.md](cikarim.md) |
| `base/train.py` | Mozaik-150M ön eğitimi (birden fazla GPU'da `torchrun` ile) | [egitim.md](../egitim/egitim.md) |
| `base/evaluate.py` | Base model değerlendirmesi | [degerlendirme.md](degerlendirme.md) |
| `base/generate.py` | Base model ile metin tamamlama | [cikarim.md](cikarim.md) |
| `sft/train.py` | Sohbet eğitimi; base modelden başlar | [egitim.md](../egitim/egitim.md) |
| `sft/evaluate.py` | Sohbet modeli değerlendirmesi: SFT BPB, testler, 50 soruluk sohbet seti, hız | [degerlendirme.md](degerlendirme.md) |
| `sft/chat.py` | Sohbet modeliyle etkileşimli konuşma | [cikarim.md](cikarim.md) |

## Ortak kurallar

- Her betikte `--help` çalışır; ayarlar `argparse` ile verilir.
- **Uzun süren her işlem tqdm ile kalan süreyi gösterir:** veri hazırlama (kaynak ve bayt), eğitim
  (adım), BPB ölçümü (kaynak ve batch), testler (soru), örnek üretimi (istem), hız ölçümü
  ([gelistirme.md](../gelistirme/gelistirme.md#betikler-ve-ilerleme-göstergesi)).
- Colab'da betikleri `%run scripts/...` ile çalıştırın: çubuklar tek satırda güncellenir.
  `!python` ile çalıştırılırsa çubuklar 30 saniyede bir yeni satır olarak yazılır.
- **Kayıt yerleri argümanla verilir**, böylece Colab'da Drive bağlanıp oraya yazılabilir:
  veri için `--data-dir`, checkpoint'ler için `--checkpoint-dir`.
- Kaldığı yerden devam: veri hazırlama tamamlanan kaynakları atlar, eğitim son checkpoint'ten sürer.

| Ortak seçenek | Varsayılan | Anlamı |
|---|---|---|
| `--device` | `auto` (CUDA varsa GPU) | Çalışılacak cihaz |
| `--seed` | `42` | Rastgelelik tohumu |
| `--quiet` | kapalı | İlerleme çubuklarını kapatır |

## Veri: `data/download.py` ve `data/process.py`

Veri iki ayrı adımda hazırlanır. Pilot ve full karışımları **%50 Türkçe, %50 İngilizcedir**.

```bash
python scripts/data/download.py --target pilot     # → data/raw/pilot
python scripts/data/process.py  --target pilot     # → data/pilot (~2 GB)

python scripts/data/download.py --target base      # → data/raw/base
python scripts/data/process.py  --target base      # → data/base (~13.5 GB seen)

python scripts/data/download.py --target sft       # → data/raw/sft
python scripts/data/process.py  --target sft       # → data/sft
```

### 1. `download.py`: indirme

Kaynakları Hugging Face'ten **akışla** okur (veri setinin tamamını indirmez), yalnızca metin
alanlarını alır ve `<raw-dir>/<kaynak>/` altında sıkıştırılmış JSONL parçalarına yazar.
Tamamlanan kaynaklar atlanır. Yarım kalan indirme son doğrulanmış parçadan sürer.
Önceden okunmuş satırlar sıralı akışlarda tekrar okunabilir. [Optimizasyon kılavuzu](../egitim/optimizasyon.md)
sıkıştırma, kaynak sürümü, zaman aşımı ve düşük RAM ayarlarını açıklar.

| Seçenek | Anlamı |
|---|---|
| `--target` | `pilot`, `base` ya da `sft` ([veri.md](../tasarim/veri.md)) |
| `--raw-dir` | **Ham verinin yazılacağı klasör** (varsayılan `data/raw/<target>`); ör. Drive |
| `--sources` | Virgülle ayrılmış kaynak adları; boşsa hepsi |
| `--overfetch` | Hedefin kaç katı indirileceği (varsayılan 1,4; SFT 1,2) |
| `--download-workers`, `--max-ram-gb` | Eşzamanlı kaynak sayısı ve işçi seçimi için RAM bütçesi |
| `--part-mib`, `--compression`, `--compression-level` | Varsayılanlar 64 MiB, gzip ve 1. Zstd de desteklenir. |
| `--adaptive-overfetch`, `--process-to` | Ön eğitimde kabul oranından hedef hesapla veya biten kaynakları verilen dizine işle |
| `--force` | Ham dosyası olan kaynakları yeniden indir |

İlerleme: dış çubuk biten kaynakları sayar ve o an inen kaynağın adını gösterir. İç çubuk o
kaynağın inen baytını hedefe karşı (SFT'de konuşma sayısını) hız ve kalan süreyle gösterir.
Ön eğitim verisinde her kaynak ayrı bir süreçte iner, ama iç çubuk da notebook'un (ya da
terminalin) kendi sürecinde çizilir; Colab'da `%run` ile yerinde ve canlı güncellenir.
Bir kaynak hata verirse `HATA <kaynak>: …` satırı anında yazılır, diğer kaynaklar inmeye devam
eder. Ctrl+C / ■ sonrasında tamamlanan parçalar korunur.

### 2. `process.py`: işleme

İnternet gerekmez; yalnızca `--raw-dir`'deki ham dosyaları okur. Ön eğitim verisinde metni
temizler, birebir tekrarları ayıklar, her kaynaktan ~1 MB'ı doğrulamaya ayırır ve
`uint8` bayt + `uint64` dizin dosyalarına yazar. SFT'de konuşmaları denetler, tekrarları ve 24.576
baytı aşanları ayıklar, %2'sini doğrulamaya ayırır ve kimlik setini yalnızca eğitime ekler. Eğitimde blok düzenine
dizilince bağlama sığmayan konuşmalar ayrıca elenir (kelime sınırlı bloklarda 24.576, sabit
bloklarda 16.384 konum).

| Seçenek | Anlamı |
|---|---|
| `--target` | `pilot`, `base` ya da `sft` |
| `--raw-dir` | `download.py`'nin yazdığı ham veri (varsayılan `data/raw/<target>`) |
| `--data-dir` | **Eğitim verisinin yazılacağı klasör** (varsayılan `data/<target>`); ör. Drive |
| `--sources` | Virgülle ayrılmış kaynak adları; boşsa indirilmiş olanların hepsi |
| `--validation-bytes` | Kaynak başına ayrılan doğrulama metni (varsayılan 1 MB) |
| `--workers` | Temizleme ve tekrar ayıklama için süreç sayısı. İşçi sayısı çekirdek sayısına ve kullanılabilir RAM'e göre sınırlanır. Çıktı süreç sayısından bağımsız, birebir aynı. Yalnızca ön eğitim verisi. |
| `--identity-count` | SFT için kimlik konuşması sayısı (varsayılan 1.500) |
| `--force` | Tamamlanmış kaynakları yeniden işle |

Bir kaynak işlendikten sonra hedefin altında kalırsa betik, o kaynağı daha fazla indirip yeniden
işlemek için gereken iki komutu yazar (`download.py --force --overfetch 2.0`, `process.py --force`).

```
data/raw/pilot/
├── fineweb2_hq_tr/             # manifest.json ve sıkıştırılmış JSONL parçaları
├── ...
└── download.json               # kaynak başına indirilen belge ve bayt, kaynak bitti mi

data/pilot/
├── fineweb2_hq_tr.bin / .idx   # eğitim baytları ve belge sınırları
├── fineweb2_hq_tr.blocks / .bidx / .hash
├── ...
├── validation/                 # val: her kaynaktan ~1 MB
└── report.json                 # kaynak başına dil, belge, bayt, görülecek bayt
```

SFT'de `train.jsonl` ve `validation.jsonl` yanında `.ids`, `.mask`, `.offsets` ve `report.json` üretilir.

## Eğitim: `pilot/train.py`, `base/train.py`, `sft/train.py`

Üçü de aynı eğitim kodunu kullanır; ayarlar kendi yapılandırma dosyasından gelir.

```bash
python scripts/pilot/train.py --data-dir data/pilot --checkpoint-dir checkpoints/pilot
python scripts/pilot/train.py --lr 5e-3                                  # another learning rate

torchrun --nnodes=4 --nproc_per_node=4 --rdzv_endpoint=<ana_makine>:29500 scripts/base/train.py

torchrun ... scripts/sft/train.py --base checkpoints/base/mozaik-150m-base.pt
```

| Seçenek | Anlamı |
|---|---|
| `--checkpoint-dir` | **Checkpoint'lerin, kayıtların ve modelin yazılacağı klasör**; ör. Drive |
| `--data-dir` | Eğitim verisi klasörü |
| `--config` | Başka bir yapılandırma dosyası (varsayılan: betiğin kendi dosyası) |
| `--base` | Yalnızca SFT: başlangıç base modeli |
| `--resume` / `--no-resume` | Belirli checkpoint'ten devam / baştan başla (varsayılan: en son checkpoint'ten) |
| `--steps`, `--epochs`, `--lr`, `--warmup` | Dosyadaki değerleri ezer (`--epochs` yalnızca SFT) |
| `--seq-len`, `--micro-batch`, `--grad-accum` | Dizi uzunluğu (konum; blok boyutunun katı: kelime sınırlı 24, sabit 16) ve batch |
| `--sample-every`, `--eval-every`, `--ckpt-minutes` | Örnek, doğrulama ve checkpoint aralıkları |
| `--optimizer` | `muon` (hibrit Muon + AdamW, ön eğitim varsayılanı) ya da `adamw` (SFT varsayılanı) |
| `--precision`, `--compile` | `auto` (L4/A100: bf16, T4: fp16), `torch.compile` |
| `--no-plot` | Sonda `curves.png` çizme |

**Ekranda canlı olarak:**

```
eğitim:  41%|████      | 3200/7800 [18:02<25:56, 2.96adım/s, kayıp=0.951, bpb=1.372, val_bpb=1.405, lr=1.5e-03]
doğrulama BPB (adım 3000): TR 1.398 · EN 1.412 · toplam 1.405
```

- `kayıp` ve `bpb`: son 10 adımın ortalama kaybı ve eğitim BPB'si (kayıp ÷ ln 2), 10 adımda bir güncellenir.
  `val_bpb`: son doğrulama BPB'si.
- Doğrulama satırı `eval_every` adımda bir dil bazında yazılır; kaynak bazındaki ayrıntı `log.jsonl`'da.
- `sample_every` adımda bir sabit Türkçe ve İngilizce istemlerle örnek metinler.

**Durdurmak ve devam etmek:**

| Nerede | Nasıl | Ne olur |
|---|---|---|
| Terminal | **`q`** (Enter gerekmez) | O adım biter, `step_XXXXXX.pt` kaydedilir ve son kayıt işaretçisi yenilenir, eğitim kapanır |
| Colab (`%run`) | Hücrenin **■** düğmesi | Son tamamlanan adımın checkpoint'i kaydedilir |
| Terminal | **Ctrl+C** | Aynı: son tamamlanan adım kaydedilir |

Aynı komut yeniden çalıştırılınca son checkpoint'ten devam eder. Durdurulan eğitimde final model
yazılmaz; `evaluate.py` ve `generate.py` `--checkpoint-dir` ile çağrılırsa `last.pt` veya `latest.json` ile son kaydı bulur.
Çok GPU'lu eğitimde `q` isteği bütün süreçlere iletilir. Notebook çekirdeğinde (`%run`) klavye
betiğe ulaşmadığı için orada `q` yerine ■ kullanılır.

**Durdurunca bellek:** Terminalde her betik ayrı bir süreçtir; nasıl biterse bitsin (normal, `q`,
Ctrl+C, hata) işletim sistemi bütün RAM'i ve GPU belleğini geri alır. Colab'da betikler `%run` ile
notebook'un kendi sürecinde çalışır. Orada notebook'un çalıştırdığı betikler (indirme, işleme,
eğitim, değerlendirme, üretim, sohbet) ■'i kendileri yakalar:

- Betiğin tuttuğu veri (model, tekrar ayıklama anahtarları, tamponlar) bırakılır ve PyTorch'un
  önbellekte tuttuğu GPU belleği boşaltılır; normal bitişte de GPU önbelleği boşaltılır.
- Betik `durduruldu` yazıp 130 koduyla çıkar. Notebook `SystemExit: 130` gösterir; bash
  betikleri (`set -e`) sonraki adıma geçmez.

Yakalanmayan bir durdurmada IPython hatanın kaydını saklar ve kayıt, kesilen fonksiyonların
bütün değişkenlerini bellekte tutar. RAM'in tamamen sıfırlanması için **Çalışma zamanı → Oturumu
yeniden başlat** yine en kesin yoldur; Drive'daki dosyalar yerinde kalır.

**Yanlış checkpoint'ten devam etmeye karşı:**

- Her checkpoint hem mimari yapılandırmasını (`model_config`) ve ağırlık yapısını hem de
  eğitildiği verinin özetini (`report.json`'dan) taşır. Klasördeki checkpoint farklı bir mimariyle
  (veya eski `v0.8.29` öncesi sürümlerle) ya da başka bir veriyle eğitildiyse eğitim devam etmez,
  açık bir hata (`ResumeError`) verir. Yeni bir `--checkpoint-dir` ya da `--no-resume` gerekir.
  Verisini kaydetmeyen eski (v0.8.8 öncesi) checkpoint'lerden de devam edilmez; bilerek devam
  etmek için `--trust-checkpoint` eklenir.
- `--no-resume` ile sıfırdan başlarken klasördeki eski eğitimin dosyaları silinmez,
  `previous-<tarih>/` alt klasörüne taşınır. Böylece kayıtlar karışmaz.
- Devam ederken `log.jsonl` ve `samples.jsonl`'daki, checkpoint adımından sonraki satırlar silinir;
  o adımlar yeniden eğitildiği için iki kez yazılmazlar.
- **Veri de kaldığı yerden sürer:** checkpoint, tamamlanan adımlarda okunan dizi (SFT'de mikro
  batch) sayısını taşır; devam ederken akış o kadar ileri sarılır (belge uzunluklarıyla, birkaç
  saniyede). Model aynı veriyi tekrar görmez, verinin sonu atlanmaz.

**Çıktı** (`--checkpoint-dir` altında):

```
checkpoints/pilot/
├── mozaik-20m-base.pt     # final model (SFT: mozaik-150m-chat.pt)
├── last.pt                # sabit bağlantı, desteklenmezse latest.json
├── step_XXXXXX.pt         # son 3 adım checkpoint'i
├── log.jsonl              # 10 adımda bir: ortalama kayıp ve bpb, her adımın kaybı, gradyan normu, lr, hız;
│                          # doğrulama BPB'si (kaynak ve dil)
├── samples.jsonl          # ara örnek metinler
└── curves.png             # eğitim BPB (her adım, %1'lik SMA, 10 adımlık ortalama) ve TR / EN / toplam doğrulama BPB
```

## Değerlendirme: `pilot/evaluate.py`, `base/evaluate.py`, `sft/evaluate.py`

Eğitilmiş modeli `--checkpoint-dir` (ya da doğrudan `--checkpoint`) ile bulur, ölçer ve Türkçe
Markdown rapor yazar.

```bash
python scripts/pilot/evaluate.py --checkpoint-dir checkpoints/pilot --data-dir data/pilot
python scripts/base/evaluate.py
python scripts/sft/evaluate.py
```

| | pilot / base | sft |
|---|---|---|
| BPB | Kaynak, dil (TR/EN) ve toplam; blok içi konum tanısı | Sohbet doğrulama setinde, asistan cevapları |
| Testler | ARC-TR, HellaSwag-TR, PIQA-TR, Belebele TR/EN | Aynı testler, sohbet şablonuyla |
| Üretim | Sabit istemlerle örnek metinler | 50 soruluk sohbet seti (`<rapor>_chat.jsonl`) |
| Hız | Bayt/s, ilk bayt, bellek | Aynı |
| Rapor | `reports/pilot.md`, `reports/base.md` (+ `.json`) | `reports/sft.md` (+ `.json`) |

| Seçenek | Anlamı |
|---|---|
| `--checkpoint-dir` / `--checkpoint` | Modelin bulunduğu klasör / model dosyası |
| `--data-dir` | BPB için veri (varsayılan: yapılandırmadaki) |
| `--tasks`, `--limit` | Testler (boş: atla) ve test başına soru (pilotta 200) |
| `--report` | Rapor yolu |
| `--skip-chat` | Yalnızca SFT: sohbet setini atla |
| `--seq-len`, `--batch-size`, `--precision` | Ölçüm ayarları (`--seq-len` varsayılanı modelin bağlamı: kelime sınırlı 24.576, sabit 16.384) |

Testlerin verisi indirilemezse değerlendirme onları atlar, raporu yine yazar. Ayrıntılar:
[degerlendirme.md](degerlendirme.md).

## Üretim: `pilot/generate.py`, `base/generate.py`

Metin tamamlama: **istemi biz yazarız**, model devam ettirir.

```bash
python scripts/pilot/generate.py                                   # interactive: type prompts
python scripts/pilot/generate.py --prompt "Bir varmış bir yokmuş,"
python scripts/base/generate.py --prompt-file prompts.txt --out generations.jsonl
```

İstem verilmezse etkileşimli çalışır: `İstem:` satırına yazılan her metin akışlı olarak tamamlanır;
boş satır ya da `/quit` çıkar.

| Seçenek | Varsayılan | Anlamı |
|---|---|---|
| `--checkpoint-dir` / `--checkpoint` | yapılandırmadaki | Model klasörü / dosyası |
| `--prompt` / `--prompt-file` | — | Tek istem ya da satır başına bir istem (tqdm ile) |
| `--max-bytes` | 300 | Üretilecek en fazla bayt |
| `--temperature`, `--top-p`, `--top-k`, `--repetition-penalty` | 0,7 / 0,9 / 0 / 1,1 | Örnekleme ([cikarim.md](cikarim.md#8-örnekleme)) |
| `--precision` | `auto` | `fp32`, `fp16`, `bf16`, `int8` (yalnızca CPU), `int4` (paketli 4-bit, CPU/GPU) |
| `--compile` | kapalı | `torch.compile` ile üretim adımlarını derle |
| `--batch-size` | 1 | `--prompt-file` ile toplu üretim boyutu |
| `--out` | — | `--prompt-file` sonuçlarının JSONL dosyası |

## Sohbet: `sft/chat.py`

```bash
python scripts/sft/chat.py
python scripts/sft/chat.py --checkpoint-dir /content/drive/MyDrive/mozaik/checkpoints/sft
```

```
Sen: Merhaba! Bana kısa bir masal anlatır mısın?
Mozaik: Bir varmış bir yokmuş, ...
```

| Komut | Anlamı |
|---|---|
| `/clear` | Konuşmayı sıfırla |
| `/system <metin>` | Sistem mesajını değiştir |
| `/set temperature=0.5` | Örnekleme ayarını değiştir |
| `/save <dosya>` | Konuşmayı JSON olarak kaydet |
| `/quit` | Çık |

Bağlam (1.024 blok: kelime sınırlı bloklarda 24.576 konum ≈ 20.500 bayt, sabit bloklarda 16.384
bayt) dolarsa en eski mesajlar konuşmadan çıkarılır.

## Tek komutla: `bash/pilot.sh`, `bash/base.sh`, `bash/sft.sh`

Her biri dört adımı sırayla çalıştırır: **veri indirme → veri işleme → eğitim → değerlendirme**.
Her adım kaldığı yerden devam ettiği için betik yarıda kesilirse yeniden çalıştırmak yeter. Eğitim
`q` ile durdurulursa değerlendirme atlanır ve devam etme yolu yazılır.

```bash
bash scripts/bash/pilot.sh
bash scripts/bash/pilot.sh --lr 3e-3                     # extra options go to train.py
ROOT=/content/drive/MyDrive/mozaik bash scripts/bash/pilot.sh

bash scripts/bash/base.sh                                # torchrun on all GPUs of this machine
SKIP_DATA=1 TORCHRUN_ARGS="--nnodes=4 --nproc_per_node=4 --rdzv_endpoint=host:29500" \
    bash scripts/bash/base.sh                            # several nodes; data prepared once beforehand

bash scripts/bash/sft.sh                                 # from $ROOT/checkpoints/base/mozaik-150m-base.pt
BASE_MODEL=/path/to/mozaik-150m-base.pt bash scripts/bash/sft.sh
```

| Ortam değişkeni | Anlamı |
|---|---|
| `ROOT` | `data/`, `checkpoints/`, `reports/` klasörlerinin kökü (varsayılan: repo); ör. Drive |
| `PYTHON` | Python yorumlayıcısı (varsayılan `python`) |
| `CONFIG` | Varsayılan yerine başka bir yapılandırma dosyası (eğitim ve değerlendirme) |
| `SKIP_DATA=1` / `SKIP_EVAL=1` | Veri adımlarını / değerlendirmeyi atla |
| `EVAL_ARGS` | Değerlendirmeye ek seçenekler, ör. `"--limit 500"` |
| `NPROC`, `TORCHRUN_ARGS` | base ve sft: GPU sayısı (varsayılan: hepsi) / çok makine için torchrun seçenekleri |
| `BASE_MODEL` | Yalnızca sft: başlangıç base modeli |

Betiğe verilen ek seçenekler (`"$@"`) eğitim betiğine geçer. Ortak kod `scripts/bash/common.sh`'te.

## Test

`tests/test_scripts.py` bütün betikleri sahte veriyle, `configs/tiny.toml` modeliyle CPU'da uçtan uca
çalıştırır: pilot (eğitim, üretim, değerlendirme), base ve SFT (eğitim,
sohbet, değerlendirme), veri işleme. `tests/test_bash_scripts.py` üç bash betiğini aynı şekilde
baştan sona çalıştırır; CI'da bash betikleri ayrıca `shellcheck` ile denetlenir.
`tests/train/test_stop.py` `q` ve kesme ile durdurmayı ve devam etmeyi sınar. `tests/test_docs.py`, belgelerde geçen her betik ve yapılandırma dosyasının
var olduğunu denetler.

## Yeni betik eklerken

1. Mantığı `src/mozaik/` altına (komutlar için `mozaik.cli`) yaz ve test et; betik yalnızca onu çağırır.
2. `--help`, ortak seçenekler, kayıt yeri seçenekleri ve tqdm ilerlemesi zorunlu.
3. Bu belgeye ve `scripts/README.md`'ye ekle.
