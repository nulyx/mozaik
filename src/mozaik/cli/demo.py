"""``scripts/demo/app.py``: the Gradio demo page in the browser."""

from __future__ import annotations

import argparse

from mozaik.cli import load_generator
from mozaik.demo import DEFAULT_FILE, DEFAULT_REPO, build_demo, download_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Mozaik modeliyle tarayıcıda metin tamamlama (Gradio). Model verilmezse "
        f"Hugging Face'ten indirilir: {DEFAULT_REPO}"
    )
    parser.add_argument("--checkpoint", help="local model file (default: download from the Hub)")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"Hub repo (default: {DEFAULT_REPO})")
    parser.add_argument("--file", default=DEFAULT_FILE, help=f"file in the repo ({DEFAULT_FILE})")
    parser.add_argument("--title", default="Mozaik-20M Pilot (Base)", help="page title")
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto (default)")
    parser.add_argument(
        "--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16", "int8"]
    )
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve on the network")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    args = parser.parse_args(argv)

    path = args.checkpoint or download_model(args.repo, args.file)
    gen = load_generator(path, args.device, args.precision)
    build_demo(gen, args.title).launch(
        server_name=args.host, server_port=args.port, share=args.share
    )
