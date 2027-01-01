# notebooks

Google Colab notebook'ları. Notebook'lar yalnızca `scripts/` betiklerini `%run` ile çalıştırır;
eğitim mantığı ve ayarlar `src/mozaik/` ile `configs/` altındadır. Hepsi repoyu klonlar ya da
günceller (`git pull`), veriyi indirip işler, eğitir ve sonuçları gösterir; veri ve checkpoint'ler
Google Drive'a yazılır.

| Notebook | Model | GPU | Not |
|---|---|---|---|
| `pilot_train.ipynb` | Mozaik-20M | 1 × L4 | ~2 saat; Drive ~4 GB |
| `base_train.ipynb` | Mozaik-150M base | henüz belli değil | Tek GPU'da birden fazla oturum; Drive ~23 GB |
| `sft_train.ipynb` | Mozaik-150M sohbet | henüz belli değil | Base modeli Drive'da olmalı |

Durdurmak için hücrenin ■ düğmesi: checkpoint kaydedilir, yeniden çalıştırınca devam eder.

Colab'da açmak: Dosya → Notebook aç → GitHub → `nulyx/mozaik`.
Ayrıntılar: [docs/egitim/pilot.md](../docs/egitim/pilot.md#colab-notebooku),
[docs/egitim/egitim.md](../docs/egitim/egitim.md).

Notebook elle değiştirildiyse çıktıları temizleyip kaydedin (`tests/test_notebooks.py` denetler).
