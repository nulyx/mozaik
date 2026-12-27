# Notebook'lar

`notebooks/` klasöründeki Jupyter notebook'ları **Google Colab'da** çalıştırılmak üzere hazırlanır.
**Pilot eğitimi (Mozaik-20M) notebook'larda yapılır**; Mozaik-300M'nin ön eğitimi ise 15 T4'lük
kümede betiklerle yapılır ([betikler.md](betikler.md)).

## İlkeler

- **Mantık pakette, notebook'ta değil.** Notebook'lar yalnızca `mozaik` paketini kurar ve çağırır;
  her hücre kısa ve açıklamalıdır. Böylece notebook'taki ve betikteki davranış aynıdır.
- **Dil:** Hücre açıklamaları (Markdown) Türkçe; kod ve kod yorumları İngilizce (AGENTS.md kural 8).
- **Kalıcılık:** Colab oturumu kapanabilir. Veri ve checkpoint'ler **Google Drive'a** yazılır,
  eğitim kaldığı yerden devam edebilir.
- **İlerleme:** tqdm Colab'da notebook çubuğu (`tqdm.auto`) olarak görünür; ara örnek çıktılar
  hücre çıktısına yazılır.
- Çıktıları temizlenmiş hâlde commit edilir (`nbstripout` ya da "Clear all outputs").

## Notebook listesi

### Pilot (Colab, T4 veya L4)

| Notebook | Görev | Süre (yaklaşık) |
|---|---|---|
| `01_pilot_data.ipynb` | Pilot verisini (~2 GB) hazırlar ve Drive'a yazar | ~30–60 dk (CPU ağırlıklı) |
| `02_pilot_train.ipynb` | Mozaik-20M'i eğitir; ara örnek çıktıları gösterir | T4: ~45–60 dk · L4: ~25–35 dk |
| `03_pilot_lr_sweep.ipynb` | Öğrenme oranı denemesi (7,5e-4 / 1,5e-3 / 3e-3, ~2.000 adım) | T4: ~30 dk |
| `04_pilot_eval.ipynb` | BPB, örnek üretim, kontrol listesi ([pilot.md](pilot.md#kontrol-listesi)) | ~10 dk |

### Çıkarım (Colab ya da yerel)

| Notebook | Görev |
|---|---|
| `inference_generate.ipynb` | Bir checkpoint yükleyip metin tamamlama; örnekleme ayarlarıyla oynama |
| `inference_chat.ipynb` | SFT modeliyle etkileşimli sohbet (Colab form alanlarıyla) |
| `inference_benchmark.ipynb` | Hız ve bellek ölçümü: fp16 / int8, `torch.compile` açık/kapalı |

Çıkarım notebook'ları pilot modeliyle de, Mozaik-300M ile de çalışır; checkpoint yolu ilk hücrede seçilir.
Ayrıntılar: [cikarim.md](cikarim.md).

## Colab'da GPU seçimi

| | T4 | L4 |
|---|---|---|
| Bellek | 16 GB | 24 GB |
| Hassasiyet | fp16 + GradScaler | **bf16** (GradScaler gerekmez) |
| Attention | Bellek dostu çekirdek | FlashAttention (SDPA otomatik seçer) |
| Pilot hızı | 1× | ~1,5–2× |
| Mikro batch (Mozaik-20M) | 4 dizi | 6–8 dizi |

Notebook GPU türünü kendisi algılar ve hassasiyeti buna göre seçer:

```python
import torch

major, _ = torch.cuda.get_device_capability()
precision = "bf16" if major >= 8 else "fp16"  # L4 (sm_89) -> bf16, T4 (sm_75) -> fp16
```

## Pilot eğitim notebook'unun akışı

`02_pilot_train.ipynb`:

1. **Kurulum:** Drive bağlama, repoyu klonlama ve paketi kurma, GPU kontrolü.
   ```python
   from google.colab import drive, userdata

   drive.mount("/content/drive")
   try:
       url = f"https://{userdata.get('GITHUB_TOKEN')}@github.com/nulyx/mozaik"
   except Exception:  # no secret: the repository is public
       url = "https://github.com/nulyx/mozaik"
   !test -d /content/mozaik || git clone -q {url} /content/mozaik
   !pip install -q -e "/content/mozaik[train]"
   ```
   Repo özel olduğu sürece Colab'ın **🔑 Secrets** bölümüne `GITHUB_TOKEN` adıyla, yalnızca bu repoyu
   okuyabilen bir token eklenir. Repo klonlandığı için testler de Colab'da çalıştırılabilir.
2. **Ayarlar:** Tek bir hücrede (Colab form alanları): veri ve checkpoint klasörü (Drive), öğrenme
   oranı, örnek aralığı (varsayılan 250 adım), doğrulama aralığı. Mikro batch GPU'ya göre seçilir
   (T4: 4 × 4, L4: 8 × 2; ikisi de adım başına ~256 KB). Adım sayısı veri raporundan hesaplanır.
3. **Veri:** `01_pilot_data.ipynb`'nin Drive'a yazdığı ~2 GB pilot verisi okunur. Hızlı okuma için
   önce Colab'ın yerel diskine kopyalanır.
4. **Eğitim:** `mozaik.train` çağrılır. Hücre çıktısında:
   - ilerleme çubuğu (adım, kayıp, öğrenme oranı, kalan süre),
   - **her 250 adımda** sabit Türkçe ve İngilizce istemlerle örnek çıktılar,
   - her 1.000 adımda doğrulama BPB'si.
5. **Kaydetme:** Checkpoint'ler 15 dakikada bir ve her 1.000 adımda Drive'a yazılır.
6. **Devam:** Oturum koparsa notebook yeniden çalıştırılır; son checkpoint otomatik bulunur
   (`resume="auto"`).
7. **Grafikler:** Eğitim sonunda kayıp ve BPB eğrileri çizilir, örnek çıktılar tablo olarak gösterilir.

## Colab'a özel notlar

- **Oturum süresi:** Oturumlar birkaç saat sonra ya da boşta kalınca kapanabilir. Pilot ~1 saatte
  bittiği için genelde tek oturuma sığar; yine de 15 dakikalık checkpoint aralığı korunur.
- **Drive alanı:** Pilot verisi (~2 GB) ve checkpoint'ler (her biri ~260 MB, son birkaçı tutulur)
  ücretsiz 15 GB'a sığar.
- **Birim tüketimi:** T4 ve L4, Colab'ın en ucuz GPU'ları arasındadır; pilot birkaç birim tutar.
- **Sabit tohum:** Aynı ayarlarla tekrar çalıştırıldığında aynı sonuçlar alınır.

## Test

`tests/test_notebooks.py` her notebook'un geçerli olduğunu, çıktılarının temizlendiğini ve kod
hücrelerinin derlendiğini denetler. Notebook'lardaki çağrılar `tests/test_scripts.py`'deki uçtan uca
testle aynı paket fonksiyonlarını kullanır.

## Klasör yapısı

```
notebooks/
├── 01_pilot_data.ipynb
├── 02_pilot_train.ipynb
├── 03_pilot_lr_sweep.ipynb
├── 04_pilot_eval.ipynb
├── inference_generate.ipynb
├── inference_chat.ipynb
└── inference_benchmark.ipynb
```
