# scripts

Komut satırı betikleri, modele göre klasörlü. Her betik `mozaik.cli` içindeki ortak kodu çağıran
birkaç satırdır; pilot, base ve SFT aynı eğitim, değerlendirme ve üretim kodunu kullanır.

| Klasör | Betikler | Yapılandırma |
|---|---|---|
| `data/` | `download.py`: 1. veri indirme · `process.py`: 2. veri işleme (`--target pilot / base / sft`) | — |
| `pilot/` | `train.py`, `evaluate.py`, `generate.py` | `configs/pilot.toml` |
| `base/` | `train.py`, `evaluate.py`, `generate.py` | `configs/mozaik-300m-base.toml` |
| `sft/` | `train.py` (base modelden), `evaluate.py`, `chat.py` | `configs/mozaik-300m-sft.toml` |
| `demo/` | `app.py`: tarayıcıda Gradio demo sayfası (`--checkpoint-dir` veya dosya seçici) | — |
| `bash/` | `pilot.sh`, `base.sh`, `sft.sh`: indirme → işleme → eğitim → değerlendirme, tek komutla | — |

```bash
python scripts/<klasör>/<betik>.py --help
```

Kayıt yerleri argümanla verilir (Colab'da Drive için): ham veri `--raw-dir`, işlenmiş veri
`--data-dir`, checkpoint'ler `--checkpoint-dir`. Eğitimde ilerleme çubuğu kalan süreyi ve canlı BPB'yi gösterir;
`q` checkpoint kaydedip çıkar.

## Hızlı örnek (CPU, birkaç saniye)

```bash
python scripts/pilot/train.py --config configs/tiny.toml --steps 20 --checkpoint-dir checkpoints/tiny
python scripts/pilot/generate.py --config configs/tiny.toml --checkpoint-dir checkpoints/tiny --prompt "Bugün"
```

Tüm seçenekler ve çıktılar: **[docs/kullanim/betikler.md](../docs/kullanim/betikler.md)**

## Kurallar

- Ayarlar `argparse` ile komut satırından verilir; her betikte `--help` çalışır.
- Uzun süren her işlem **tqdm** ile ilerleme çubuğu gösterir: yüzde, işlenen miktar, hız ve
  kalan süre. Ayrıntılar: [docs/gelistirme/gelistirme.md](../docs/gelistirme/gelistirme.md#betikler-ve-ilerleme-göstergesi).
- `tests/test_scripts.py` bütün betikleri uçtan uca çalıştırır.
