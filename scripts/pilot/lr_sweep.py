"""Short runs with several peak learning rates from one run config; picks the lowest BPB."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli import add_common_args  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Öğrenme oranı denemesi.")
    parser.add_argument("--config", default="configs/pilot.toml", help="run config to start from")
    parser.add_argument("--data", help="data directory (default: from the config)")
    parser.add_argument("--out", default="checkpoints/lr_sweep")
    parser.add_argument(
        "--lrs", default="7.5e-4,1.5e-3,3e-3", help="comma-separated learning rates"
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--seq-len", type=int, help="default: from the config")
    add_common_args(parser)
    args = parser.parse_args()

    from mozaik.train.curves import mean_bpb
    from mozaik.train.run_config import load_run_config
    from mozaik.train.trainer import train

    results, name = {}, None
    for lr in [float(x) for x in args.lrs.split(",") if x]:
        print(f"==== lr = {lr:g} ====")
        cfg = load_run_config(
            args.config,
            data=args.data,
            out=f"{args.out}/lr_{lr:g}",
            steps=args.steps,
            lr=lr,
            warmup=args.warmup,
            seq_len=args.seq_len,
            sample_every=max(args.steps // 2, 1),
            eval_every=args.steps,
            resume="auto",
            seed=args.seed,
            device=args.device,
            quiet=args.quiet,
        )
        name = cfg.model
        r = train(cfg)
        results[f"{lr:g}"] = {"final_loss": r["loss"], "mean_bpb": mean_bpb(r["validation"])}

    ranked = sorted(results.items(), key=lambda kv: kv[1]["mean_bpb"] or kv[1]["final_loss"])
    lines = [
        "# Öğrenme oranı denemesi",
        "",
        f"{name}, {args.steps} adım ({args.config})",
        "",
        "| Öğrenme oranı | Son kayıp | Ortalama BPB |",
        "|---|---:|---:|",
    ]
    lines += [f"| {lr} | {v['final_loss']:.4f} | {v['mean_bpb']:.4f} |" for lr, v in ranked]
    lines += ["", f"**En iyi:** {ranked[0][0]}"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lr_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "lr_sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
