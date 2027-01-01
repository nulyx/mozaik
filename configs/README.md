# configs

Her model ve eğitim bir TOML dosyasıyla tanımlanır: `name`, `[model]` (mimari) ve `[train]`
(eğitim ayarları). Pilot, base ve SFT aynı eğitim koduyla çalışır; her grubun betiği kendi dosyasını
kullanır:

```bash
python scripts/pilot/train.py      # configs/pilot.toml
python scripts/pilot/train.py --config configs/pilot-fixed.toml   # comparison: fixed 16-byte blocks
python scripts/base/train.py       # configs/mozaik-150m-base.toml
python scripts/sft/train.py        # configs/mozaik-150m-sft.toml
python scripts/pilot/train.py --config configs/tiny.toml --steps 20   # quick CPU run
```

| Dosya | Model | Blok modu | Aşama | Donanım |
|---|---|---|---|---|
| `pilot.toml` | Mozaik-20M | kelime sınırlı (`"word"`) | ön eğitim | 1 × L4 |
| `pilot-fixed.toml` | Mozaik-20M | sabit 16 bayt (`"fixed"`) | ön eğitim (karşılaştırma) | 1 × L4 |
| `mozaik-150m-base.toml` | Mozaik-150M | kelime sınırlı (`"word"`) | ön eğitim | henüz belli değil |
| `mozaik-150m-sft.toml` | Mozaik-150M | base'den (`"word"`) | sohbet | henüz belli değil |
| `tiny.toml` | test modeli | kelime sınırlı (`"word"`) | ön eğitim | CPU |

Varsayılan blok modu kelime sınırlı bloklardır (`block_mode = "word"`, `units_per_block = 6`,
`word_min_fill = 16`); sabit bloklar için `block_mode = "fixed"`, `units_per_block = 4` ve
`max_seq_len` / `seq_len` 16'nın katı (`pilot-fixed.toml`).

Ayrıntılar: [docs/egitim/yapilandirma.md](../docs/egitim/yapilandirma.md)

0.9.0 ile ön eğitim 60 dizilik global batch, SFT ise adım başına yaklaşık 65.536 asistan
baytı hedefler. Yeni alanlar ile isteğe bağlı ölçüm, EMA ve yeniden hesaplama ayarları
[optimizasyon kılavuzunda](../docs/egitim/optimizasyon.md) açıklanır.
