# configs

Her model ve eğitim bir TOML dosyasıyla tanımlanır: `name`, `[model]` (mimari) ve `[train]`
(eğitim ayarları). Pilot, base ve SFT aynı eğitim koduyla çalışır; her grubun betiği kendi dosyasını
kullanır:

```bash
python scripts/pilot/train.py      # configs/pilot.toml
python scripts/base/train.py       # configs/mozaik-300m-base.toml
python scripts/sft/train.py        # configs/mozaik-300m-sft.toml
python scripts/pilot/train.py --config configs/tiny.toml --steps 20   # quick CPU run
```

| Dosya | Model | Aşama | Donanım |
|---|---|---|---|
| `pilot.toml` | Mozaik-20M | ön eğitim | 1 × L4 |
| `mozaik-300m-base.toml` | Mozaik-300M | ön eğitim | henüz belli değil |
| `mozaik-300m-sft.toml` | Mozaik-300M | sohbet | henüz belli değil |
| `tiny.toml` | test modeli | ön eğitim | CPU |

Ayrıntılar: [docs/egitim/yapilandirma.md](../docs/egitim/yapilandirma.md)
