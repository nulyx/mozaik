# notebooks

Colab notebook'ları: pilot eğitimi (T4 / L4) ve çıkarım. Ayrıntılar: [docs/notebooklar.md](../docs/notebooklar.md).
Notebook'lar yalnızca `mozaik` paketini çağırır; mantık `src/mozaik/` altında tutulur.

| Notebook | GPU | Görev |
|---|---|---|
| `01_pilot_data.ipynb` | gerekmez | ~2 GB pilot verisini hazırlar (isteğe bağlı SFT verisi) |
| `02_pilot_train.ipynb` | T4 / L4 | Mozaik-20M ön eğitimi, ara örnekler, grafikler |
| `03_pilot_lr_sweep.ipynb` | T4 / L4 | Üç öğrenme oranını kısa eğitimle karşılaştırır |
| `04_pilot_eval.ipynb` | T4 / L4 | Testler, BPB, çoktan seçmeli testler, üretim, hız, rapor |
| `inference_generate.ipynb` | önerilir | Metin tamamlama |
| `inference_chat.ipynb` | önerilir | Sohbet modeliyle konuşma |
| `inference_benchmark.ipynb` | önerilir | fp32 / fp16 / bf16 / int8 hız ve bellek |

Sıra: `01` → (`03`) → `02` → `04`. Repo özel olduğu sürece Colab **🔑 Secrets** bölümüne
`GITHUB_TOKEN` eklenmelidir.

Notebook'lar elle değiştirildikten sonra çıktılar temizlenmelidir (`tests/test_notebooks.py` denetler).
