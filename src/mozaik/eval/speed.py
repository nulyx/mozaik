"""Generation speed and memory measurements."""

from __future__ import annotations

import time

import torch


def measure_speed(
    generator,
    prompt_bytes: int = 256,
    new_bytes: int = 256,
    repeats: int = 3,
    quiet: bool = True,
) -> dict:
    """Bytes per second, time to first byte and cache/GPU memory for greedy generation."""
    device = generator.device
    reserve = min(max(new_bytes, 1), 2)
    prompt_bytes = min(prompt_bytes, max(0, generator.cfg.max_seq_len - reserve))
    prompt = [ord("a") + (i % 26) for i in range(prompt_bytes)]

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    from mozaik.progress import tqdm

    first, rates = [], []
    for _ in tqdm(range(repeats), desc="hız", unit="tekrar", disable=quiet):
        state = generator.new_state()
        sync()
        t0 = time.perf_counter()
        generator.prefill(state, prompt)
        generator.feed(state, int(generator.next_logits(state).argmax()))
        sync()
        ttfb = time.perf_counter() - t0
        first.append(ttfb)
        t1 = time.perf_counter()
        n = 0
        for _ in range(max(new_bytes - 1, 0)):
            if state.t >= generator.cfg.max_seq_len:
                break
            logits = generator.next_logits(state)
            generator.feed(state, int(logits.argmax()))
            n += 1
        sync()
        rates.append(n / max(time.perf_counter() - t1, 1e-9) if n else 1.0 / max(ttfb, 1e-9))
    from mozaik.inference.quantization import is_quantized, model_weight_bytes

    dtype = "int8" if is_quantized(generator.model) else str(generator.dtype).replace("torch.", "")
    return {
        "device": str(device),
        "dtype": dtype,
        "bytes_per_s": float(sum(rates) / len(rates)),
        "time_to_first_byte_s": float(sum(first) / len(first)),
        "cache_mb": state.memory_bytes() / 1e6,
        "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 1e6
        if device.type == "cuda"
        else None,
        "weights_mb": model_weight_bytes(generator.model) / 1e6,
    }
