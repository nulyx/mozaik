# Demo

Mozaik modellerini tarayıcıda denemek için [Gradio](https://www.gradio.app/) sayfası. İki sekme var:

| Sekme | Modeller | Ne yapar |
|---|---|---|
| **Generate** | Pilot (20M), Base (300M) | İstemi model devam ettirir; çıktı geldikçe görünür |
| **Chat** | Chat (300M SFT) | Çok turlu sohbet; sistem istemi değiştirilebilir |

```bash
pip install -e ".[demo]"          # gradio + huggingface_hub
python scripts/demo/app.py        # http://127.0.0.1:7860
```

Her sekmede bir model listesi var; varsayılan seçili olan, mevcut en büyük modeldir. Listede yalnızca
**erişilebilen** modeller görünür: yerel dosyası verilenler ve Hugging Face'te yayınlananlar.
Base ve sohbet modeli yayınlanınca kod değişmeden listeye girer; sohbet modeli yokken Chat
sekmesi bunu yazar. Modeller ilk kullanıldıklarında indirilip yüklenir ve bellekte kalır
(300M fp32 ~1,2 GB). CPU'da çalışır, GPU varsa onu kullanır.

| Model | Hugging Face reposu | Dosya | Durum |
|---|---|---|---|
| Pilot | [bilgicoderteam/Mozaik-20M-Pilot-Base](https://huggingface.co/bilgicoderteam/Mozaik-20M-Pilot-Base) | `mozaik-20m-base.pt` | Yayında |
| Base | `bilgicoderteam/Mozaik-300M-Base` | `mozaik-300m-base.pt` | Planlanan ad |
| Chat | `bilgicoderteam/Mozaik-300M-Chat` | `mozaik-300m-chat.pt` | Planlanan ad |

Repo ve dosya adları `src/mozaik/demo/app.py` içindeki `MODELS` tablosunda; yayın adları
değişirse yalnızca orası güncellenir.

## Seçenekler

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--pilot`, `--base`, `--sft` | Hub | Yerel model dosyası, ör. `--base checkpoints/base/mozaik-300m-base.pt` |
| `--offline` | kapalı | Hub'a bakma; yalnızca yerel dosyalar |
| `--title` | `Mozaik` | Sayfa başlığı |
| `--device`, `--precision` | `auto` | `generate.py` ile aynı (`int8` dahil) |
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
