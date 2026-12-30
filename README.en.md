<div align="center">

<img src="docs/assets/logo.svg" alt="Mozaik" width="460">

<br>

### A bilingual language model that assembles bytes piece by piece

*A byte-level, hierarchical Turkish–English LLM trained from scratch*

[Türkçe](README.md) · **English**

<br>

![Status](https://img.shields.io/badge/status-in_development-orange?style=for-the-badge)
![Version](https://img.shields.io/badge/version-0.8.31-blue?style=for-the-badge)
[![CI](https://img.shields.io/github/actions/workflow/status/nulyx/mozaik/ci.yml?branch=main&label=tests&style=for-the-badge)](https://github.com/nulyx/mozaik/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/license-Apache_2.0-green?style=for-the-badge)

</div>

> The detailed documentation (`docs/`, `PLAN.md`, `DEVLOG.md`) is in Turkish. The code, its
> comments and docstrings, and all script options are in English.

---

## What is Mozaik?

**Mozaik** (Turkish for *mosaic*) is an experimental model architecture study. Like a mosaic
that builds a large picture from small tiles, the model reads text from its smallest pieces,
**UTF-8 bytes**, and assembles them step by step into meaning. It is **trained from scratch**
on **Turkish and English in equal shares (50% / 50%)**.

Most language models split text with a tokenizer. Mozaik has none: bytes are compressed
**16×** in two stages, so the large model works on a short sequence of blocks.

> **Result:** ~299M parameters of capacity, trained at only ~27M operations per byte.

---

## Architecture

<p align="center">
<img src="docs/assets/mimari.svg" alt="Mozaik architecture: 16 bytes are compressed into one block in two stages, a global transformer works on blocks, the decoder expands them back into bytes" width="100%">
</p>

| Level | Unit | Roughly | In context |
|:--|:--|:--|--:|
| **Byte** | 1 byte | a letter | 16,384 |
| **Unit** | 4 bytes | a syllable, a word piece | 4,096 |
| **Block** | 16 bytes | ~2.3 words | 1,024 |

| Part | Role | Parameters |
|:--|:--|--:|
| **Encoder** | Compresses bytes into blocks in two stages | ~13M |
| **Global transformer** | Does the main reasoning over 1,024 blocks | ~271M |
| **Local decoder + MTP** | Expands blocks into units and bytes (+1-step training MTP head) | ~15.5M |

- **No tokenizer:** 256 bytes + a few special tokens (vocabulary 272)
- **Lossless:** `decode(encode(text)) == text`
- **Universal:** Turkish, English, emoji, code; no unknown tokens
- **Fair to both languages:** no language detection, syllabification or vocabulary choices

---

## Quick start

```bash
git clone https://github.com/nulyx/mozaik
cd mozaik
pip install -e .                 # model, training, inference (with PyTorch)
pip install -e ".[data]"         # + datasets, to download the training data
pip install -e ".[hf]"           # + huggingface_hub, to download models from Hugging Face
pip install -e ".[demo]"         # + gradio, for the browser demo
pip install -e ".[dev]"          # + development tools
```

> **Compatibility note (v1 pilot):** The existing **v1 pilot** weights on
> [Hugging Face](https://huggingface.co/bilgicoderteam/Mozaik-20M-Pilot-Base) and
> [GitHub Releases](https://github.com/nulyx/mozaik/releases/tag/mozaik-20m-v1) were trained on the
> legacy architecture (`v0.8.16`) and cannot be loaded with `v0.8.30+`. Check out `37e8e7c`
> (`v0.8.29`) to run legacy v1; the weights will be updated once the new pilot is trained.

```bash
git checkout 37e8e7c             # only needed for legacy v1 pilot weights
pip install -e ".[hf]"
hf download bilgicoderteam/Mozaik-20M-Pilot-Base mozaik-20m-base.pt --local-dir checkpoints/pilot
python scripts/pilot/generate.py --prompt "Once upon a time,"
```

Or try it in the browser: text completion with the pilot and base models, chat with the chat
model (models are downloaded from Hugging Face automatically):

```bash
pip install -e ".[demo]"
python scripts/demo/app.py       # http://127.0.0.1:7860 · --share: temporary public link
```

From Python:

```python
from mozaik.inference import Generator

gen = Generator.load("checkpoints/pilot/mozaik-20m-base.pt")
print(gen.complete("Once upon a time,", max_bytes=200))
```

The KV cache is kept only for blocks, so even at full context it is ~25 MB.

---

## Training

Every model is built in three steps: **download data → process data → train**.

```bash
bash scripts/bash/pilot.sh     # Mozaik-20M, end to end
bash scripts/bash/base.sh      # Mozaik-300M base (all GPUs of the machine via torchrun)
bash scripts/bash/sft.sh       # chat model from the base model
```

Step by step, for the pilot:

```bash
python scripts/data/download.py --target pilot   # 1. download → data/raw/pilot
python scripts/data/process.py  --target pilot   # 2. process  → data/pilot (~2 GB, 50% TR / 50% EN)
python scripts/pilot/train.py                    # 3. train    → checkpoints/pilot
python scripts/pilot/evaluate.py                 # report → reports/pilot.md
```

Press **`q`** during training to save a checkpoint and stop; running the same command again
resumes. Colab notebooks: [`pilot_train`](notebooks/pilot_train.ipynb) ·
[`base_train`](notebooks/base_train.ipynb) · [`sft_train`](notebooks/sft_train.ipynb).

---

## Roadmap

| | Stage | Status |
|:-:|:--|:-:|
| 0 | Design: data, input, architecture, training | Done |
| 1 | Code: byte input, data pipeline, model, training, inference, evaluation, scripts | Done |
| 2 | Pilot (Mozaik-20M, bytes + 16×, ~2 GB, 1 × L4) | Next: v2 (v1 done with the old architecture) |
| 3 | Pretraining: Mozaik-300M | Pending |
| 4 | Chat fine-tuning (SFT) | Pending |
| 5 | Comparison and report | Pending |
| 6 | Release on Hugging Face and demo | Pending |

---

## Acknowledgements

- **MegaByte** and **Byte Latent Transformer** (Meta): the byte-level, hierarchical model idea.
- **Hourglass Transformer**: gradual compression.
- **FineWeb2, FineWeb-Edu** (Hugging Face) and **turkish-nlp-suite**: pretraining data.

---

<div align="center">

Licensed under **Apache 2.0** · piece by piece, byte by byte

</div>
