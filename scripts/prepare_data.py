"""Prepare pretraining shards or SFT conversations (docs/betikler.md)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mozaik.cli import add_common_args, seed_everything  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Veriyi akışla indirir, temizler ve bayt dosyalarına yazar."
    )
    parser.add_argument("--target", required=True, choices=["pilot", "full", "sft"])
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--sources", default="", help="comma-separated source names (default: all)")
    parser.add_argument(
        "--validation-bytes", type=int, default=1_000_000, help="held-out bytes per source"
    )
    parser.add_argument(
        "--no-near-dedup", action="store_true", help="only exact deduplication (faster)"
    )
    parser.add_argument(
        "--identity-count", type=int, default=1500, help="identity conversations (sft)"
    )
    add_common_args(parser)
    args = parser.parse_args()
    seed_everything(args.seed)
    names = [s for s in args.sources.split(",") if s] or None

    if args.target == "sft":
        from mozaik.data.prepare import prepare_sft

        report = prepare_sft(
            args.out, names, identity_count=args.identity_count, seed=args.seed, quiet=args.quiet
        )
    else:
        from mozaik.data.prepare import prepare_pretraining

        report = prepare_pretraining(
            args.out,
            args.target,
            names,
            validation_bytes=args.validation_bytes,
            near_dedup=not args.no_near_dedup,
            quiet=args.quiet,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
