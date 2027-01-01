<div align="center">

<img src="docs/assets/logo.svg" alt="Mozaik" width="460">

<br>

### A bilingual language model that assembles bytes piece by piece

*A byte-level, hierarchical Turkish–English LLM trained from scratch*

[Türkçe](README.md) · **English**

<br>

![Status](https://img.shields.io/badge/status-in_development-orange?style=for-the-badge)
![Version](https://img.shields.io/badge/version-0.9.1-blue?style=for-the-badge)
[![CI](https://img.shields.io/github/actions/workflow/status/nulyx/mozaik/ci.yml?branch=main&label=tests&style=for-the-badge)](https://github.com/nulyx/mozaik/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/license-Apache_2.0-green?style=for-the-badge)

</div>

> The detailed documentation (`docs/`, `PLAN.md`, `DEVLOG.md`) is in Turkish. The code, its
> comments and docstrings, and all script options are in English.

---

**0.9.0** · The sampler tracks text bytes per source and saves document offsets per process.
Downloads use resumable parts. Legacy raw files remain readable.
[Migration, low-memory settings and experimental options (in Turkish)](docs/egitim/optimizasyon.md)

## What is Mozaik?

**Mozaik** (Turkish for *mosaic*) is an experimental model architecture study. Like a mosaic
that builds a large picture from small tiles, the model reads text from its smallest pieces,
**UTF-8 bytes**, and assembles them step by step into meaning. It is **trained from scratch**
on **Turkish and English in equal shares (50% / 50%)**.

Most language models split text with a tokenizer. Mozaik has none: bytes are compressed in two
stages into **word-bounded blocks**, so the large model works on a short sequence of blocks. By
default a block is a slot of at most 24 bytes that closes at the first space after at least 16
bytes (about 20 bytes on average, so words start at block starts). The optional **fixed mode**
(`block_mode = "fixed"`) makes every block exactly 16 bytes (16× compression).

> **Result:** ~150M parameters of capacity, trained at only ~18.5M operations per text byte
> (with fixed 16-byte blocks: ~152M parameters, ~18M operations).

---

## Architecture

<p align="center">
<img src="docs/assets/mimari.en.svg" alt="Mozaik architecture: a word-bounded slot of at most 24 bytes (closed at a space, the rest is padding) is compressed into one block in two stages; in fixed mode a block is 16 bytes. A global transformer works on blocks, the decoder expands them back into bytes" width="100%">
</p>

**Word-bounded blocks (default, `block_mode = "word"`):**

| Level | Unit | Roughly | In context |
|:--|:--|:--|--:|
| **Byte** | 1 byte | a letter | 24,576 positions (~20,500 bytes) |
| **Unit** | 4 bytes | a syllable, a word piece | 6,144 |
| **Block** | slot of ≤ 24 bytes, closed at a space | ~3 words (~20 bytes on average) | 1,024 |

**Fixed blocks (`block_mode = "fixed"`):** a block is always 16 bytes (4 units, ~2.3 words); the
context is 16,384 bytes = 4,096 units = 1,024 blocks.

| Part | Role | Parameters (word / fixed) |
|:--|:--|--:|
| **Encoder** | Compresses bytes into blocks in two stages | ~13M / ~12M |
| **Global transformer** | Does the main reasoning over 1,024 blocks | ~126M |
| **Local decoder** | Expands blocks into units and bytes | ~14M / ~13M |

- **No tokenizer:** 256 bytes + a few special tokens (vocabulary 272)
- **Lossless:** `decode(encode(text)) == text`
- **Universal:** Turkish, English, emoji, code; no unknown tokens
- **Fair to both languages:** no language detection, syllabification or vocabulary choices
- **Word-bounded blocks:** a block closes at a space after at least 16 bytes; the rest becomes
  `<pad>` and the next word starts a new block. The rule looks only at bytes already seen, and
  generation inserts the pads by itself. In fixed mode blocks are exactly 16 bytes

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

A ready-made model is available: **pilot v2** (24.12M, word-bounded blocks) on
[Hugging Face](https://huggingface.co/bilgicoderteam/Mozaik-20M-Pilot-Base) and in [GitHub Releases](https://github.com/nulyx/mozaik/releases/tag/mozaik-20m-v2). The old v1 pilot does not load with the
current code; its files remain in the Hugging Face repository's history (they run with
`v0.8.29` / `37e8e7c`). Validation BPB: **2.077** (Turkish 2.158 · English 1.866).

```bash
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

The KV cache is kept only for blocks, so even at full context it is ~21 MB.

---

## Training

Every model is built in three steps: **download data → process data → train**.

```bash
bash scripts/bash/pilot.sh     # Mozaik-20M, end to end
bash scripts/bash/base.sh      # Mozaik-150M base (all GPUs of the machine via torchrun)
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
| 2 | Pilot (Mozaik-20M, bytes + word-bounded blocks; compared with fixed 16-byte blocks, ~2 GB, 1 × L4) | Partly: v2 trained and released; evaluation and the fixed-block comparison pending |
| 3 | Pretraining: Mozaik-150M | Pending |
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
