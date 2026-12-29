"""``scripts/demo/app.py``: the Gradio demo page in the browser."""

from __future__ import annotations

import argparse

from mozaik.cli import load_generator
from mozaik.demo import MODELS, ModelRegistry, build_demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Mozaik modelleriyle tarayıcıda metin tamamlama (pilot, base) ve sohbet "
        "(SFT). Yerel dosya verilmeyen modeller Hugging Face'te yayınlandıysa oradan indirilir; "
        "yayınlanmayanlar listede görünmez."
    )
    for key, spec in MODELS.items():
        parser.add_argument(
            f"--{key}", metavar="PATH", help=f"local {spec.label} file (default: {spec.repo})"
        )
    parser.add_argument("--offline", action="store_true", help="use only the local files")
    parser.add_argument("--title", default="Mozaik", help="page title")
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto (default)")
    parser.add_argument(
        "--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16", "int8"]
    )
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve on the network")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    args = parser.parse_args(argv)

    models = ModelRegistry(
        local={key: getattr(args, key) for key in MODELS},
        use_hub=not args.offline,
        load=lambda path: load_generator(path, args.device, args.precision),
    )
    if not models.keys:
        raise SystemExit(
            "hiç model yok: yerel dosya verin (--pilot, --base, --sft) ya da çevrimiçi olun"
        )
    print("modeller: " + ", ".join(MODELS[k].label for k in models.keys), flush=True)
    build_demo(models, args.title).launch(
        server_name=args.host, server_port=args.port, share=args.share
    )
