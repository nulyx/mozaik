"""``scripts/demo/app.py``: the Gradio demo page in the browser."""

from __future__ import annotations

import argparse

from mozaik.cli import load_generator
from mozaik.demo import MODELS, ModelRegistry, build_demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Mozaik modelleriyle tarayıcıda metin tamamlama (pilot, base) ve sohbet "
        "(SFT). --checkpoint-dir ile yerel checkpoint klasörü verilebilir; verilmezse tarayıcıdaki "
        "dosya seçiciden pilot, base ve sft dosyaları seçilebilir. Dosyası olmayan modeller "
        "seçilemez."
    )
    parser.add_argument(
        "--checkpoint-dir",
        "--checkpoints-dir",
        "--checkpoints",
        dest="checkpoint_dir",
        metavar="DIR",
        help="directory containing pilot/, base/, sft/ model files (e.g. checkpoints)",
    )
    for key, spec in MODELS.items():
        parser.add_argument(
            f"--{key}", metavar="PATH", help=f"local {spec.label} file (default: {spec.repo})"
        )
    parser.add_argument("--offline", action="store_true", help="do not look up models on the Hub")
    parser.add_argument("--title", default="Mozaik", help="page title")
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto (default)")
    parser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "fp32", "fp16", "bf16", "int8", "int4"],
    )
    parser.add_argument("--compile", action="store_true", help="torch.compile generation steps")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve on the network")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    args = parser.parse_args(argv)

    explicit = {key: getattr(args, key) for key in MODELS}
    use_hub = not args.offline and not args.checkpoint_dir and not any(explicit.values())
    models = ModelRegistry(
        local=explicit,
        checkpoint_dir=args.checkpoint_dir,
        use_hub=use_hub,
        load=lambda path: load_generator(path, args.device, args.precision, compile=args.compile),
    )
    allow_file_picker = args.checkpoint_dir is None
    if not models.keys and not allow_file_picker:
        raise SystemExit(
            f"{args.checkpoint_dir} içinde kullanılabilir model dosyası bulunamadı "
            "(pilot, base veya sft .pt/.safetensors)."
        )
    if models.keys:
        print("modeller: " + ", ".join(MODELS[k].label for k in models.keys), flush=True)
    else:
        print(
            "başlangıçta model yok: tarayıcıdaki dosya seçiciden model seçebilirsiniz", flush=True
        )
    build_demo(models, args.title, allow_file_picker=allow_file_picker).launch(
        server_name=args.host, server_port=args.port, share=args.share
    )
