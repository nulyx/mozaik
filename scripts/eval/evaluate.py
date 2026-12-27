"""Evaluation: BPB, benchmarks, chat set, speed and a Markdown report (docs/betikler.md)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli import add_common_args, load_generator, seed_everything  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Mozaik değerlendirmesi.")
    parser.add_argument("command", choices=["bpb", "tasks", "chat", "speed", "all"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", help="data directory with validation/ and report.json (bpb)")
    parser.add_argument("--tasks", default="arc_tr,hellaswag_tr,piqa_tr,belebele_tr,belebele_en")
    parser.add_argument("--limit", type=int, help="maximum items per task")
    parser.add_argument("--seq-len", type=int, default=16_384)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--chat-model", action="store_true", help="score tasks with the chat template"
    )
    parser.add_argument(
        "--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16", "int8"]
    )
    parser.add_argument("--out", default="eval_outputs", help="directory for JSON/JSONL outputs")
    parser.add_argument("--report", help="write a Markdown report here (command 'all')")
    add_common_args(parser)
    args = parser.parse_args()
    seed_everything(args.seed)

    from mozaik.eval import evaluate_bpb, evaluate_tasks, measure_speed, run_chat_eval, write_report

    gen = load_generator(args.checkpoint, args.device, args.precision)
    model, device = gen.model, gen.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    seq_len = min(args.seq_len, model.cfg.max_seq_len)

    if args.command in ("bpb", "all") and args.data:
        results["bpb"] = evaluate_bpb(
            model, args.data, seq_len, batch_size=args.batch_size, device=device
        )
    if args.command in ("tasks", "all"):
        names = [t for t in args.tasks.split(",") if t]
        results["tasks"] = evaluate_tasks(model, names, args.limit, device, chat=args.chat_model)
    if args.command in ("chat", "all"):
        results["chat"] = run_chat_eval(
            gen, out / f"chat_{Path(args.checkpoint).stem}.jsonl", quiet=args.quiet
        )
    if args.command in ("speed", "all"):
        results["speed"] = measure_speed(gen)

    (out / f"{args.command}_{Path(args.checkpoint).stem}.json").write_text(
        json.dumps({k: v for k, v in results.items() if k != "chat"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.report:
        write_report(
            args.report,
            Path(args.checkpoint).stem,
            args.checkpoint,
            results.get("bpb"),
            results.get("tasks"),
            results.get("chat"),
            results.get("speed"),
        )
        print(f"rapor: {args.report}")
    print(
        json.dumps({k: v for k, v in results.items() if k != "chat"}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
