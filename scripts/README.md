# scripts

Projeyi çalıştırmak için komut satırı betikleri. Betikler yalnızca `seslem` paketini çağıran
ince sarmalayıcılardır; asıl mantık `src/seslem/` altındadır.

```bash
python scripts/<betik>.py --help
```

## Planlanan betikler

| Betik | Aşama | Görev |
|---|---:|---|
| `sozluk_olustur.py` | 2 | Örnek veriden dil tablolarını ve hece sözlüğünü çıkarır, kapsama raporu yazar |
| `veri_hazirla.py` | 3 | Kaynakları akışla okur, temizler, tokenize eder, `uint16` parçalara yazar |
| `egit.py` | 5 | Ön eğitim ve SFT (`torchrun` ile çok GPU) |
| `degerlendir.py` | 6 | BPB, Türkçe ve İngilizce testler, örnek üretim |

## Kurallar

- Ayarlar `argparse` ile komut satırından verilir; her betikte `--help` çalışır.
- Uzun süren her işlem **tqdm** ile ilerleme çubuğu gösterir: yüzde, işlenen miktar, hız ve
  kalan süre. Ayrıntılar: [docs/gelistirme.md](../docs/gelistirme.md#betikler-ve-ilerleme-göstergesi).
