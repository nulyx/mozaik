# scripts

Projeyi çalıştırmak için komut satırı betikleri. Betikler yalnızca `mozaik` paketini çağıran
ince sarmalayıcılardır; asıl mantık `src/mozaik/` altındadır.

```bash
python scripts/<betik>.py --help
```

Tüm betiklerin seçenekleri, örnekleri ve çıktıları: **[docs/betikler.md](../docs/betikler.md)**

## Betikler

| Betik | Aşama | Görev |
|---|---:|---|
| `prepare_data.py` | 2 | Kaynakları akışla okur, temizler, `uint8` bayt dosyalarına ve dizine yazar |
| `train.py` | 4 | Ön eğitim ve SFT (`torchrun` ile çok GPU) |
| `generate.py` | 5 | Metin tamamlama (base model) |
| `chat.py` | 5 | Etkileşimli sohbet (SFT model) |
| `evaluate.py` | 6 | BPB, Türkçe ve İngilizce testler, sohbet seti, hız, Markdown rapor |

## Hızlı örnek (CPU, birkaç saniye)

```bash
python scripts/train.py --stage base --model mozaik-tiny --data data/pilot --out checkpoints/tiny \
    --steps 20 --seq-len 256 --device cpu
python scripts/generate.py --checkpoint checkpoints/tiny/mozaik-tiny-base.pt --prompt "Bugün"
```

Ortak yardımcılar `mozaik.cli` modülündedir. `tests/test_scripts.py` tüm betikleri uçtan uca çalıştırır.

## Kurallar

- Ayarlar `argparse` ile komut satırından verilir; her betikte `--help` çalışır.
- Uzun süren her işlem **tqdm** ile ilerleme çubuğu gösterir: yüzde, işlenen miktar, hız ve
  kalan süre. Ayrıntılar: [docs/gelistirme.md](../docs/gelistirme.md#betikler-ve-ilerleme-göstergesi).
