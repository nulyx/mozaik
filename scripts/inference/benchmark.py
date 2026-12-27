"""Generation speed and memory at several precisions (docs/kullanim/cikarim.md)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli import add_common_args, seed_everything  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Çıkarım hızı ve bellek karşılaştırması.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--precisions",
        default="fp32,auto,int8",
        help="comma-separated: fp32, fp16, bf16, auto (GPU) and int8 (CPU)",
    )
    parser.add_argument("--prompt-bytes", type=int, default=512)
    parser.add_argument("--new-bytes", type=int, default=256)
    add_common_args(parser)
    args = parser.parse_args()
    seed_everything(args.seed)

    import torch

    from mozaik.eval import measure_speed
    from mozaik.inference import Generator
    from mozaik.inference.quantization import dynamic_int8
    from mozaik.train.checkpoint import load_model

    gpu = torch.cuda.is_available() and args.device != "cpu"
    rows = {}
    for p in [x for x in args.precisions.split(",") if x]:
        if p == "int8":
            label, gen = "CPU int8", Generator(dynamic_int8(load_model(args.checkpoint)))
        elif gpu:
            gen = Generator.load(args.checkpoint, device="cuda", precision=p)
            label = f"GPU {str(gen.dtype).removeprefix('torch.')}"
        elif p in ("fp32", "auto"):
            label, gen = (
                "CPU float32",
                Generator.load(args.checkpoint, device="cpu", precision="fp32"),
            )
        else:
            continue
        if label not in rows:
            rows[label] = measure_speed(
                gen, args.prompt_bytes, args.new_bytes, repeats=1 if "CPU" in label else 3
            )

    print("| Ayar | bayt/s | İlk bayt (s) | Önbellek (MB) | Ağırlık (MB) |")
    print("|---|---:|---:|---:|---:|")
    for label, r in rows.items():
        print(
            f"| {label} | {r['bytes_per_s']:.0f} | {r['time_to_first_byte_s']:.3f} | "
            f"{r['cache_mb']:.1f} | {r['weights_mb']:.1f} |"
        )


if __name__ == "__main__":
    main()
