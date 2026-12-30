# Yapılandırma dosyaları

Pilot da ana model de **aynı eğitim altyapısıyla** (`mozaik.train.Trainer`, `mozaik.cli.train`)
eğitilir. Hangi modelin nasıl eğitileceğini yalnızca `configs/` klasöründeki TOML dosyası belirler:
model mimarisi ve eğitim ayarları tek dosyada durur. Her model grubunun betiği kendi dosyasını
varsayılan olarak kullanır:

| Betik | Varsayılan yapılandırma |
|---|---|
| `scripts/pilot/train.py` | `configs/pilot.toml` |
| `scripts/base/train.py` | `configs/mozaik-300m-base.toml` |
| `scripts/sft/train.py` | `configs/mozaik-300m-sft.toml` |

```bash
python scripts/pilot/train.py
torchrun --nproc_per_node=4 scripts/base/train.py
python scripts/pilot/train.py --config my-pilot.toml       # another file of the same stage
```

Betik, dosyanın aşamasını denetler: `sft/train.py` bir base dosyasıyla çalışmaz.

## Dosyalar

| Dosya | Model | Aşama | Donanım | Not |
|---|---|---|---|---|
| `pilot.toml` | Mozaik-20M (23,46M) | ön eğitim | 1 × L4 | batch ve adım `"auto"`, Muon + AdamW |
| `mozaik-300m-base.toml` | Mozaik-300M (297,71M) | ön eğitim | henüz belli değil | gradient checkpointing açık, Muon + AdamW |
| `mozaik-300m-sft.toml` | Mozaik-300M | sohbet | henüz belli değil | `mozaik-300m-base.toml`'dan türer, AdamW |
| `tiny.toml` | test modeli (0,19M) | ön eğitim | CPU | testler ve hızlı deneme |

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
- **MTP açma/kapama:** `[model] mtp_depth` başlığı oluşturur (`0` kapalı, varsayılan; `1` açık).
  Mimari alanıdır: farklı değerle kaydedilmiş bir checkpoint'ten devam edilemez. `[train] mtp_weight`
  kaybın ağırlığıdır ve yalnızca `mtp_depth > 0` iken kullanılır; `0` ise başlık çalıştırılmaz ve
  dondurulur (SFT böyle). Komut satırı seçeneği yoktur; dosyada ya da `extends` ile değiştirilir.

## `"auto"` değerler

| Alan | `"auto"` ne yapar |
|---|---|
| `micro_batch` | GPU'ya göre: L4 / A100 8, T4 4, CPU 2 dizi |
| `grad_accum` | GPU ve adım başına ~256 KB olacak şekilde |
| `steps` | Base: `<data>/report.json`'daki `seen_bytes` ÷ (dizi uzunluğu × mikro batch × biriktirme × GPU sayısı). SFT: turdan hesaplanır |

Çözülen değerler eğitim başında ekrana yazılır ve checkpoint'e kaydedilir.

## Komut satırından ezme

Eğitim betiklerindeki seçenekler dosyadaki değerleri ezer (`--lr`, `--steps`, `--data-dir`,
`--checkpoint-dir`, `--resume` ...). Kalıcı bir değişiklik için yeni bir dosya yazmak daha iyidir:

```toml
# pilot-lr3e-3.toml, next to pilot.toml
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
| `mozaik.train.optim` | Hibrit `MuonAdamW` optimizatörü (`optimizer = "muon"`) |
| `mozaik.train.autoconf` | `"auto"` değerlerin çözümü |
| `mozaik.train.curves` | `log.jsonl` okuma, `curves.png` çizimi |

`tests/train/test_run_config.py` her dosyanın yüklendiğini, pilot ve 300M dosyalarındaki mimarinin
belgelenen parametre sayılarını (23,46M ve 297,71M) verdiğini ve hatalı dosyaların reddedildiğini denetler.
