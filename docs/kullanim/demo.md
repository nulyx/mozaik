# Demo

Bir Mozaik base modelini tarayıcıda denemek için [Gradio](https://www.gradio.app/) sayfası.
İstem yazılır, model metni bayt bayt devam ettirir; çıktı geldikçe görünür.

```bash
pip install -e ".[demo]"          # gradio + huggingface_hub
python scripts/demo/app.py        # http://127.0.0.1:7860
```

Model verilmezse pilot modeli Hugging Face'ten indirilir
([bilgicoderteam/Mozaik-20M-Pilot-Base](https://huggingface.co/bilgicoderteam/Mozaik-20M-Pilot-Base));
indirilen dosya önbellekte kalır. CPU'da çalışır, GPU varsa onu kullanır.

## Seçenekler

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--checkpoint` | — | Yerel model dosyası, ör. `checkpoints/pilot/mozaik-20m-base.pt` |
| `--repo`, `--file` | pilot modeli | Hub'dan indirilecek repo ve dosya |
| `--title` | `Mozaik-20M Pilot (Base)` | Sayfa başlığı |
| `--device`, `--precision` | `auto` | `generate.py` ile aynı |
| `--host`, `--port` | `127.0.0.1`, `7860` | Ağda açmak için `--host 0.0.0.0` |
| `--share` | kapalı | Geçici, herkese açık `gradio.live` bağlantısı (Colab'da işe yarar) |

Sayfadaki ayarlar: en fazla yeni bayt, sıcaklık, top-p, tekrar cezası ve tohum (-1: rastgele).

Çıktının altında üretimin neden bittiği yazar: model metni `<eos>` ile bitirdi, `<|end|>` ile
sırasını bitirdi ya da bayt sınırına ulaşıldı (`generate.py`'deki `(eos)` / `(end)` / `(sınır)`).
Base modeller genelde sınıra kadar yazar; EOS eğitimde belge başına bir kez geçtiği için olasılığı
çok küçüktür ve top-p bunu çoğu zaman keser.

## Colab

```bash
!git clone https://github.com/nulyx/mozaik && cd mozaik && pip install -q -e ".[demo]"
!python mozaik/scripts/demo/app.py --share
```

Çıktıdaki `gradio.live` bağlantısı oturum açık kaldığı sürece çalışır.

## Hugging Face Space

Demo bir Space olarak yayınlanmadı: Hugging Face, ücretsiz CPU'da Gradio Space için kişisel
hesaplarda PRO, organizasyonlarda Team planı istiyor (Aralık 2026). Kod Space'e hazır:
`mozaik.demo.build_demo(generator)` sayfayı kurar, `launch()` çağrısı yeter.

## Modül yapısı

```
src/mozaik/demo/
└── app.py      # build_demo (Gradio sayfası), stream_completion, download_model
src/mozaik/cli/demo.py      # komut satırı seçenekleri
scripts/demo/app.py         # betik
```
