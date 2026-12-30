# Demo

Mozaik modellerini tarayıcıda denemek için [Gradio](https://www.gradio.app/) sayfası. İki sekme var:

| Sekme | Modeller | Ne yapar |
|---|---|---|
| **Generate** | Pilot (20M), Base (300M) | İstemi model devam ettirir; çıktı geldikçe görünür |
| **Chat** | Chat (300M SFT) | Çok turlu sohbet; sistem istemi değiştirilebilir |

```bash
pip install -e ".[demo]"                       # gradio + huggingface_hub
python scripts/demo/app.py                     # http://127.0.0.1:7860 (dosya seçici açık)
python scripts/demo/app.py --checkpoint-dir checkpoints  # pilot/, base/, sft/ otomatik bulunur
```

Her sekmede yalnızca **mevcut (dosyası bulunan)** modeller seçilebilir; dosyası olmayan ya da
verilmeyen modeller seçilemez.

- **`--checkpoint-dir DIR`** verildiğinde klasör altındaki `pilot/`, `base/` ve `sft/` model
  dosyaları (`.safetensors` veya `.pt`, final yoksa `last.pt`) kendiliğinden taranır; yalnızca
  bulunan modeller etkinleşir.
- **`--checkpoint-dir` verilmezse** sayfanın üstünde **Model dosyaları (Pilot / Base / SFT)**
  dosya seçicisi açılır; tarayıcıdan işletim sisteminin dosya penceresiyle `.pt` veya
  `.safetensors` dosyalarını seçerek ilgili modelleri anında etkinleştirebilirsiniz.

Modeller ilk kullanıldıklarında yüklenir ve bellekte kalır (300M bf16 safetensors ~600 MB, fp32
~1,2 GB). CPU'da çalışır, GPU varsa onu kullanır.

| Model | Hugging Face reposu | Dosya | Durum |
|---|---|---|---|
| Pilot | [bilgicoderteam/Mozaik-20M-Pilot-Base](https://huggingface.co/bilgicoderteam/Mozaik-20M-Pilot-Base) | `mozaik-20m-base.pt` | Yayında *(eski v1 mimari: `v0.8.29` / `37e8e7c` gerekir; pilot v2 eğitilince güncellenecek)* |
| Base | `bilgicoderteam/Mozaik-300M-Base` | `mozaik-300m-base.pt` | Planlanan ad |
| Chat | `bilgicoderteam/Mozaik-300M-Chat` | `mozaik-300m-chat.pt` | Planlanan ad |

Repo ve dosya adları `src/mozaik/demo/app.py` içindeki `MODELS` tablosunda; yayın adları
değişirse yalnızca orası güncellenir.

## Seçenekler

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--checkpoint-dir` | — | `pilot/`, `base/`, `sft/` model dosyalarını içeren checkpoint klasörü (`--checkpoints` de olur) |
| `--pilot`, `--base`, `--sft` | Hub / dosya seçici | Tekil yerel model dosyası (`.pt` veya `.safetensors`), `--checkpoint-dir`'i ezer |
| `--offline` | kapalı | Hub'a bakma; yalnızca yerel / seçilen dosyalar |
| `--title` | `Mozaik` | Sayfa başlığı |
| `--device`, `--precision` | `auto` | `generate.py` ile aynı (`fp32`, `fp16`, `bf16`, `int8`, `int4`) |
| `--compile` | kapalı | `torch.compile` ile üretim adımlarını derle |
| `--host`, `--port` | `127.0.0.1`, `7860` | Ağda açmak için `--host 0.0.0.0` |
| `--share` | kapalı | Geçici, herkese açık `gradio.live` bağlantısı (Colab'da işe yarar) |

Ayarlar (iki sekmede de): en fazla yeni bayt, sıcaklık, top-p, tekrar cezası ve tohum (-1: rastgele).

Çıktının altında üretimin neden bittiği yazar: model metni `<eos>` ile bitirdi, `<|end|>` ile
sırasını bitirdi ya da bayt sınırına ulaşıldı (`generate.py`'deki `(eos)` / `(end)` / `(sınır)`).
Base modeller genelde sınıra kadar yazar; EOS eğitimde belge başına bir kez geçtiği için olasılığı
çok küçüktür ve top-p bunu çoğu zaman keser. Sohbet modelinin cevabı `<|end|>` ile bitirmesi beklenir.

Sohbette geçmiş bağlam penceresine sığmazsa en eski turlar atılır (`ChatSession`, `sft/chat.py` ile
aynı kod).

## Colab

```bash
!git clone https://github.com/nulyx/mozaik && cd mozaik && pip install -q -e ".[demo]"
!python mozaik/scripts/demo/app.py --share
```

Çıktıdaki `gradio.live` bağlantısı oturum açık kaldığı sürece çalışır.

## Hugging Face Space

Demo bir Space olarak yayınlanmadı: Hugging Face, ücretsiz CPU'da Gradio Space için kişisel
hesaplarda PRO, organizasyonlarda Team planı istiyor (Aralık 2026). Kod Space'e hazır:
`mozaik.demo.build_demo(ModelRegistry())` sayfayı kurar, `launch()` çağrısı yeter.

## Modül yapısı

```
src/mozaik/demo/
└── app.py      # MODELS, ModelRegistry, build_demo, stream_completion, stream_chat
src/mozaik/cli/demo.py      # komut satırı seçenekleri
scripts/demo/app.py         # betik
```
