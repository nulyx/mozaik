# notebooks

Google Colab notebook'ları. Notebook'lar yalnızca `scripts/` betiklerini çalıştırır; eğitim mantığı ve
ayarlar `src/mozaik/` ile `configs/` altındadır.

| Notebook | GPU | Görev |
|---|---|---|
| `pilot_train.ipynb` | T4 / L4 | Repoyu klonlar ya da günceller, pilot verisini hazırlar, `configs/pilot.toml` ile eğitir |

Ayrıntılar: [docs/egitim/pilot.md](../docs/egitim/pilot.md#colab-notebooku)

Notebook elle değiştirildiyse çıktıları temizleyip kaydedin (`tests/test_notebooks.py` denetler).
