"""Text completion with a base (or chat) model (docs/betikler.md)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mozaik.cli import (
    add_common_args,
    add_sampling_args,
    load_generator,
    sampling_kwargs,
    seed_everything,
)  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Metin tamamlama.")
    parser.add_argument("--checkpoint", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt", help="text to continue")
    group.add_argument("--prompt-file", help="one prompt per line")
    parser.add_argument("--out", help="JSONL output for --prompt-file")
    add_sampling_args(parser)
    add_common_args(parser)
    args = parser.parse_args()
    seed_everything(args.seed)
    gen = load_generator(args.checkpoint, args.device, args.precision)
    from mozaik.tokenizer import BOS_ID, encode

    if args.prompt is not None:
        print(args.prompt, end="", flush=True)
        t0, n = time.perf_counter(), 0
        for piece in gen.stream(
            [BOS_ID, *encode(args.prompt)], args.max_bytes, args.seed, **sampling_kwargs(args)
        ):
            n += len(piece.encode("utf-8"))
            print(piece, end="", flush=True)
        print(
            f"\n\n[{n} bayt, {n / max(time.perf_counter() - t0, 1e-9):.0f} bayt/s]", file=sys.stderr
        )
        return

    prompts = [
        line.rstrip("\n")
        for line in Path(args.prompt_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = []
    for p in prompts:
        rows.append(
            {
                "prompt": p,
                "output": gen.complete(p, args.max_bytes, args.seed, **sampling_kwargs(args)),
            }
        )
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
