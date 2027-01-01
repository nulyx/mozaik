"""``scripts/{pilot,base}/generate.py``: text completion with prompts we write ourselves."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mozaik.cli import (
    PROFILES,
    add_common_args,
    add_model_args,
    add_sampling_args,
    load_generator,
    resolve_checkpoint,
    sampling_kwargs,
    seed_everything,
    stop_cleanly,
)


def _complete(gen, prompt: str, args) -> None:
    from mozaik.inference.generator import stop_mark
    from mozaik.tokenizer import BOS_ID, encode

    print(prompt, end="", flush=True)
    t0, n = time.perf_counter(), 0
    for piece in gen.stream(
        [BOS_ID, *encode(prompt)], args.max_bytes, args.seed, **sampling_kwargs(args)
    ):
        n += len(piece.encode("utf-8"))
        print(piece, end="", flush=True)
    print(f" {stop_mark(gen.last_stop)}", flush=True)
    print(f"[{n} bayt, {n / max(time.perf_counter() - t0, 1e-9):.0f} bayt/s]", file=sys.stderr)


@stop_cleanly()
def main(profile_name: str, argv: list[str] | None = None) -> None:
    profile = PROFILES[profile_name]
    parser = argparse.ArgumentParser(
        description=f"{profile.title} ile metin tamamlama. İstem verilmezse etkileşimli: "
        "istemi siz yazarsınız, model devam ettirir."
    )
    add_model_args(parser, profile)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt", help="text to continue")
    group.add_argument("--prompt-file", help="one prompt per line")
    parser.add_argument("--out", help="JSONL output for --prompt-file")
    parser.add_argument(
        "--batch-size", type=int, default=1, help="prompts per batch for --prompt-file"
    )
    add_sampling_args(parser, max_bytes=300)
    add_common_args(parser)
    args = parser.parse_args(argv)
    seed_everything(args.seed)
    _, checkpoint = resolve_checkpoint(args)
    gen = load_generator(checkpoint, args.device, args.precision, compile=args.compile)

    if args.prompt is not None:
        _complete(gen, args.prompt, args)
        return

    if args.prompt_file:
        from mozaik.progress import tqdm

        prompts = [
            p for p in Path(args.prompt_file).read_text(encoding="utf-8").splitlines() if p.strip()
        ]
        rows = []
        bs = max(1, args.batch_size)
        for i in tqdm(range(0, len(prompts), bs), desc="üretim", unit="batch", disable=args.quiet):
            chunk = prompts[i : i + bs]
            if len(chunk) == 1:
                out_text = gen.complete(
                    chunk[0], args.max_bytes, args.seed, **sampling_kwargs(args)
                )
                rows.append({"prompt": chunk[0], "output": out_text, "stop": gen.last_stop})
            else:
                outs = gen.complete_batch(chunk, args.max_bytes, args.seed, **sampling_kwargs(args))
                for p, o, stop in zip(chunk, outs, gen.last_stops, strict=True):
                    rows.append({"prompt": p, "output": o, "stop": stop})
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"yazıldı: {args.out}")
        else:
            print(text, end="")
        return

    print(
        f"{profile.title} · {checkpoint.name}\nBir metin başlangıcı yazın; çıkmak için boş satır ya da /quit."
    )
    while True:
        try:
            prompt = input("\nİstem: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not prompt.strip() or prompt.strip() == "/quit":
            return
        _complete(gen, prompt, args)
