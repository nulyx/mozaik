"""Fixed prompts used to show sample outputs while training (docs/egitim.md)."""

from __future__ import annotations

import torch

BASE_PROMPTS: list[tuple[str, str]] = [
    ("tr", "Türkiye'nin en kalabalık şehri"),
    ("tr", "Bir varmış bir yokmuş,"),
    ("tr", "Bilim insanları yaptıkları yeni araştırmada"),
    ("en", "The history of mathematics"),
    ("en", "Once upon a time,"),
    ("en", "Scientists have discovered"),
]

SFT_PROMPTS: list[tuple[str, str]] = [
    ("tr", "Fotosentez nedir? Kısaca anlat."),
    ("tr", "Bana kısa bir şiir yaz."),
    ("tr", "Sen kimsin?"),
    ("en", "What is the capital of France?"),
    ("en", "Translate to Turkish: Good morning!"),
    ("en", "Give me three tips for learning a new language."),
]


@torch.no_grad()
def generate_samples(
    model,
    stage: str,
    max_bytes: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 1234,
) -> list[dict]:
    """Generate one completion per fixed prompt with a fixed seed (comparable across steps)."""
    from mozaik.inference.generator import Generator

    gen = Generator(model)
    out = []
    prompts = SFT_PROMPTS if stage == "sft" else BASE_PROMPTS
    for lang, prompt in prompts:
        if stage == "sft":
            text = gen.chat_reply(
                [{"role": "user", "content": prompt}],
                max_bytes=max_bytes,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
            )
        else:
            text = gen.complete(
                prompt, max_bytes=max_bytes, temperature=temperature, top_p=top_p, seed=seed
            )
        out.append({"lang": lang, "prompt": prompt, "output": text, "stop": gen.last_stop})
    return out


def format_samples(samples: list[dict], header: str) -> str:
    """One line per sample, ending in ``(eos)``/``(end)`` if the model stopped or ``(sınır)``."""
    from mozaik.inference.generator import stop_mark

    lines = [f"──── {header} ────"]
    for s in samples:
        one_line = s["output"].replace("\n", " ⏎ ")
        mark = stop_mark(s.get("stop"))
        lines.append(
            f"[{s['lang'].upper()}] {s['prompt']}{' → ' if '?' in s['prompt'] else ''}{one_line}"
            + (f" {mark}" if mark else "")
        )
    return "\n".join(lines)
