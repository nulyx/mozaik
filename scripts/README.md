# scripts

Projeyi çalıştırmak için komut satırı betikleri. Betikler yalnızca `mozaik` paketini çağıran
ince sarmalayıcılardır; asıl mantık `src/mozaik/` altındadır.

```bash
python scripts/<betik>.py --help
```

## Planlanan betikler

| Betik | Aşama | Görev |
|---|---:|---|
| `veri_hazirla.py` | 2 | Kaynakları akışla okur, temizler, `uint8` bayt dosyalarına ve dizine yazar |
| `egit.py` | 4 | Ön eğitim ve SFT (`torchrun` ile çok GPU) |
| `uret.py` | 5 | Metin tamamlama (base model) |
| `sohbet.py` | 5 | Etkileşimli sohbet (SFT model) |
| `degerlendir.py` | 5b | BPB, Türkçe ve İngilizce testler, sohbet seti |
| `hece_sozluk.py` | 6 | Karşılaştırma modeli için hece sözlüğü (isteğe bağlı) |

## Kurallar

- Ayarlar `argparse` ile komut satırından verilir; her betikte `--help` çalışır.
- Uzun süren her işlem **tqdm** ile ilerleme çubuğu gösterir: yüzde, işlenen miktar, hız ve
  kalan süre. Ayrıntılar: [docs/gelistirme.md](../docs/gelistirme.md#betikler-ve-ilerleme-göstergesi).
