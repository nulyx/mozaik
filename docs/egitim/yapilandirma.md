# Yapılandırma dosyaları

Pilot da ana model de **aynı eğitim altyapısıyla** (`mozaik.train.Trainer`, `scripts/train/train.py`)
eğitilir. Hangi modelin nasıl eğitileceğini yalnızca `configs/` klasöründeki TOML dosyası belirler:
model mimarisi ve eğitim ayarları tek dosyada durur.

```bash
python scripts/train/train.py --config configs/pilot.toml
torchrun --nproc_per_node=4 scripts/train/train.py --config configs/mozaik-300m-base.toml
```

## Dosyalar

| Dosya | Model | Aşama | Donanım | Not |
|---|---|---|---|---|
| `pilot.toml` | Mozaik-20M (22,7M) | ön eğitim | tek T4 / L4 | batch ve adım `"auto"` |
| `pilot-sft.toml` | Mozaik-20M | sohbet | tek T4 / L4 | isteğe bağlı; `pilot.toml`'dan türer |
| `mozaik-300m-base.toml` | Mozaik-300M (294,9M) | ön eğitim | 15 × T4 | gradient checkpointing açık |
| `mozaik-300m-sft.toml` | Mozaik-300M | sohbet | 15 × T4 | `mozaik-300m-base.toml`'dan türer |
| `tiny.toml` | test modeli (0,15M) | ön eğitim | CPU | testler ve hızlı deneme |

## Biçim

```toml
# Comments are allowed.
name = "mozaik-20m"            # run name; exported as <name>-base.pt / <name>-chat.pt
description = "..."            # optional
extends = "pilot.toml"         # optional: start from another file (relative path)

[model]                        # MozaikConfig fields: the architecture
d_byte = 192
global_layers = 6
# ...

[train]                        # TrainConfig fields: data, schedule, batch, checkpoints
stage = "base"                 # "base" or "sft"
data = "data/pilot"
out = "checkpoints/pilot"
lr = 1.5e-3
steps = "auto"
# ...
```

- **`[model]`**: `src/mozaik/model/config.py` içindeki `MozaikConfig` alanları. Yazılmayan alan
  varsayılan değerini (300M) alır. `[model]` hiç yoksa `name` ile aynı adlı hazır ayar kullanılır.
- **`[train]`**: `src/mozaik/train/trainer.py` içindeki `TrainConfig` alanları.
- **Bilinmeyen anahtar hata verir**; yazım hatası sessizce yok sayılmaz.
- **`extends`**: Üst dosya okunur, tablolar anahtar anahtar birleştirilir. SFT dosyaları böylece
  mimariyi base dosyasından alır; yalnızca farklı olan ayarlar yazılır.

## `"auto"` değerler

| Alan | `"auto"` ne yapar |
|---|---|
| `micro_batch` | GPU'ya göre: L4 / A100 8, T4 4, CPU 2 dizi |
| `grad_accum` | GPU ve adım başına ~256 KB olacak şekilde |
| `steps` | Base: `<data>/report.json`'daki `seen_bytes` ÷ (dizi uzunluğu × mikro batch × biriktirme × GPU sayısı). SFT: turdan hesaplanır |

Çözülen değerler eğitim başında ekrana yazılır ve checkpoint'e kaydedilir.

## Komut satırından ezme

`train.py`'deki seçenekler dosyadaki değerleri ezer (`--lr`, `--steps`, `--data`, `--out`,
`--resume` ...). Kalıcı bir değişiklik için yeni bir dosya yazmak daha iyidir:

```toml
# configs/pilot-lr3e-3.toml
extends = "pilot.toml"

[train]
lr = 3e-3
out = "checkpoints/pilot-lr3e-3"
```

## Kod

| Modül | Görev |
|---|---|
| `mozaik.train.run_config` | `load_run_config(path, **overrides)`: dosyayı okur, `extends`'i çözer, anahtarları denetler |
| `mozaik.train.trainer` | `TrainConfig`, `build_model_config` (dosyadaki mimari ya da hazır ayar) |
| `mozaik.train.autoconf` | `"auto"` değerlerin çözümü |
| `mozaik.train.curves` | `log.jsonl` okuma, `curves.png` çizimi |

`tests/train/test_run_config.py` her dosyanın yüklendiğini, pilot ve 300M dosyalarındaki mimarinin
belgelenen parametre sayılarını (22,7M ve 294,9M) verdiğini ve hatalı dosyaların reddedildiğini denetler.
