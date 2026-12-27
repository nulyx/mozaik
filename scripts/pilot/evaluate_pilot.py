"""Pilot evaluation: BPB, benchmarks, sample texts, speed and a Markdown report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli import add_common_args, load_generator, seed_everything  # noqa: E402

TASKS = "arc_tr,hellaswag_tr,piqa_tr,belebele_tr,belebele_en"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot değerlendirmesi ve raporu.")
    parser.add_argument("--checkpoint", default="checkpoints/pilot/mozaik-20m-base.pt")
    parser.add_argument("--data", default="data/pilot")
    parser.add_argument("--tasks", default=TASKS, help="comma-separated; empty to skip")
    parser.add_argument("--limit", type=int, default=200, help="items per task")
    parser.add_argument("--seq-len", type=int, default=16_384)
    parser.add_argument("--report", default="reports/mozaik-20m.md")
    add_common_args(parser)
    args = parser.parse_args()
    seed_everything(args.seed)

    from mozaik.eval import evaluate_bpb, evaluate_tasks, measure_speed, write_report
    from mozaik.train.samples import BASE_PROMPTS

    gen = load_generator(args.checkpoint, args.device)
    model, device = gen.model, gen.device
    seq_len = min(args.seq_len, model.cfg.max_seq_len)

    bpb = evaluate_bpb(model, args.data, seq_len, batch_size=4, device=device)
    print(
        "BPB:",
        {k: round(v["bpb"], 3) for k, v in bpb["languages"].items()},
        "toplam",
        round(bpb["total"]["bpb"], 3),
    )

    tasks = None
    names = [t for t in args.tasks.split(",") if t]
    if names:
        try:
            tasks = evaluate_tasks(model, names, args.limit, device)
        except Exception as exc:  # network or dataset format problems should not stop the report
            print(f"testler atlandı: {exc}", file=sys.stderr)

    samples = []
    for lang, prompt in BASE_PROMPTS:
        text = gen.complete(prompt, max_bytes=200, seed=args.seed, temperature=0.8)
        samples.append({"lang": lang, "prompt": prompt, "output": text})
        print(f"[{lang.upper()}] {prompt}{text}\n")

    speed = measure_speed(gen, prompt_bytes=min(512, seq_len // 2), new_bytes=256)
    report = write_report(
        args.report, Path(args.checkpoint).stem, args.checkpoint, bpb, tasks, None, speed
    )
    lines = ["", "## Örnek metinler", ""]
    lines += [
        f"- **[{s['lang'].upper()}]** {s['prompt']}{s['output'].replace(chr(10), ' ⏎ ')}"
        for s in samples
    ]
    with report.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    report.with_suffix(".json").write_text(
        json.dumps(
            {"bpb": bpb, "tasks": tasks, "speed": speed, "samples": samples},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"rapor: {report}")


if __name__ == "__main__":
    main()
