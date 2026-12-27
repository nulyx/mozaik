"""``scripts/data/prepare_data.py``: download (streaming), clean, deduplicate and write data."""

from __future__ import annotations

import argparse
import json

from mozaik.cli import add_common_args, seed_everything

DEFAULT_DIRS = {"pilot": "data/pilot", "full": "data/full", "sft": "data/sft"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Veriyi Hugging Face'ten akışla indirir, temizler, tekrarları ayıklar ve yazar."
    )
    parser.add_argument(
        "--target",
        required=True,
        choices=["pilot", "full", "sft"],
        help="pilot: ~2 GB (pilot), full: ~26.7 GB (base), sft: chat data",
    )
    parser.add_argument(
        "--data-dir",
        "--out",
        dest="data_dir",
        help="where to write the data, e.g. a mounted Google Drive folder (default: data/<target>)",
    )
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
    args = parser.parse_args(argv)
    seed_everything(args.seed)
    out = args.data_dir or DEFAULT_DIRS[args.target]
    names = [s for s in args.sources.split(",") if s] or None
    print(f"veri: {args.target} → {out}")

    if args.target == "sft":
        from mozaik.data.prepare import prepare_sft

        report = prepare_sft(
            out, names, identity_count=args.identity_count, seed=args.seed, quiet=args.quiet
        )
    else:
        from mozaik.data.prepare import prepare_pretraining

        report = prepare_pretraining(
            out,
            args.target,
            names,
            validation_bytes=args.validation_bytes,
            near_dedup=not args.no_near_dedup,
            quiet=args.quiet,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
