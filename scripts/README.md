# scripts

Projeyi çalıştırmak için komut satırı betikleri. Betikler yalnızca `mozaik` paketini çağıran
ince sarmalayıcılardır; asıl mantık `src/mozaik/` altındadır.

```bash
python scripts/<klasör>/<betik>.py --help
```

Tüm betiklerin seçenekleri, örnekleri ve çıktıları: **[docs/betikler.md](../docs/kullanim/betikler.md)**

## Betikler

| Betik | Aşama | Görev |
|---|---:|---|
| `data/prepare_data.py` | 2 | Kaynakları akışla okur, temizler, `uint8` bayt dosyalarına ve dizine yazar |
| `train/train.py` | 4 | Ön eğitim ve SFT (`torchrun` ile çok GPU) |
| `pilot/train_pilot.py` | 7 | Pilot eğitimi; batch ve adım sayısı otomatik, sonunda grafik |
| `pilot/lr_sweep.py` | 7 | Öğrenme oranı denemesi |
| `pilot/evaluate_pilot.py` | 7 | Pilot değerlendirmesi ve raporu |
| `eval/evaluate.py` | 6 | BPB, Türkçe ve İngilizce testler, sohbet seti, hız, Markdown rapor |
| `inference/generate.py` | 5 | Metin tamamlama (base model) |
| `inference/chat.py` | 5 | Etkileşimli sohbet (SFT model) |
| `inference/benchmark.py` | 5 | Hassasiyetlere göre hız ve bellek |

## Hızlı örnek (CPU, birkaç saniye)

```bash
python scripts/train/train.py --stage base --model mozaik-tiny --data data/pilot --out checkpoints/tiny \
    --steps 20 --seq-len 256 --device cpu
python scripts/inference/generate.py --checkpoint checkpoints/tiny/mozaik-tiny-base.pt --prompt "Bugün"
```

Ortak yardımcılar `mozaik.cli` modülündedir. `tests/test_scripts.py` tüm betikleri uçtan uca çalıştırır.

## Kurallar

- Ayarlar `argparse` ile komut satırından verilir; her betikte `--help` çalışır.
- Uzun süren her işlem **tqdm** ile ilerleme çubuğu gösterir: yüzde, işlenen miktar, hız ve
  kalan süre. Ayrıntılar: [docs/gelistirme.md](../docs/gelistirme/gelistirme.md#betikler-ve-ilerleme-göstergesi).
