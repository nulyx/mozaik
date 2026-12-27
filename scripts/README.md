# scripts

Projeyi çalıştırmak için komut satırı betikleri. Betikler yalnızca `mozaik` paketini çağıran
ince sarmalayıcılardır; asıl mantık `src/mozaik/` altındadır.

```bash
python scripts/<betik>.py --help
```

Tüm betiklerin seçenekleri, örnekleri ve çıktıları: **[docs/betikler.md](../docs/betikler.md)**

## Planlanan betikler

| Betik | Aşama | Görev |
|---|---:|---|
| `veri_hazirla.py` | 2 | Kaynakları akışla okur, temizler, `uint8` bayt dosyalarına ve dizine yazar |
| `egit.py` | 4 | Ön eğitim ve SFT (`torchrun` ile çok GPU) |
| `uret.py` | 5 | Metin tamamlama (base model) |
| `sohbet.py` | 5 | Etkileşimli sohbet (SFT model) |
| `degerlendir.py` | 6 | BPB, Türkçe ve İngilizce testler, sohbet seti |

## Kurallar

- Ayarlar `argparse` ile komut satırından verilir; her betikte `--help` çalışır.
- Uzun süren her işlem **tqdm** ile ilerleme çubuğu gösterir: yüzde, işlenen miktar, hız ve
  kalan süre. Ayrıntılar: [docs/gelistirme.md](../docs/gelistirme.md#betikler-ve-ilerleme-göstergesi).
