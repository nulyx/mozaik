# configs

Her model ve eğitim bir TOML dosyasıyla tanımlanır: `name`, `[model]` (mimari) ve `[train]`
(eğitim ayarları). Hepsi aynı betikle çalışır:

```bash
python scripts/train/train.py --config configs/pilot.toml
```

| Dosya | Model | Aşama | Donanım |
|---|---|---|---|
| `pilot.toml` | Mozaik-20M | ön eğitim | tek T4 / L4 |
| `pilot-sft.toml` | Mozaik-20M | sohbet (isteğe bağlı) | tek T4 / L4 |
| `mozaik-300m-base.toml` | Mozaik-300M | ön eğitim | 15 × T4 |
| `mozaik-300m-sft.toml` | Mozaik-300M | sohbet | 15 × T4 |
| `tiny.toml` | test modeli | ön eğitim | CPU |

Ayrıntılar: [docs/egitim/yapilandirma.md](../docs/egitim/yapilandirma.md)
