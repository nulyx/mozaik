"""``scripts/{pilot,base,sft}/evaluate.py``: BPB, benchmarks, samples or chat set, speed, report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mozaik.cli import (
    PROFILES,
    TASKS,
    Profile,
    add_common_args,
    add_model_args,
    load_generator,
    resolve_checkpoint,
    seed_everything,
    stop_cleanly,
)


def _parser(profile: Profile) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"{profile.title} değerlendirmesi ve raporu.")
    add_model_args(parser, profile)
    parser.add_argument(
        "--data-dir", "--data", dest="data", help="data with validation/ (default: from the config)"
    )
    parser.add_argument("--tasks", default=TASKS, help="comma-separated benchmarks; empty to skip")
    parser.add_argument("--limit", type=int, default=profile.task_limit, help="items per benchmark")
    parser.add_argument(
        "--report", default=profile.report, help=f"Markdown report (default: {profile.report})"
    )
    parser.add_argument(
        "--seq-len", type=int, help="positions per sequence (default: the model's context window)"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16", "int8", "int4"]
    )
    parser.add_argument("--compile", action="store_true", help="torch.compile generation steps")
    if profile.stage == "sft":
        parser.add_argument(
            "--skip-chat", action="store_true", help="skip the 50-question chat set"
        )
    add_common_args(parser)
    return parser


def _bpb(model, cfg, data_dir: Path, seq_len: int, args) -> dict | None:
    from mozaik.eval.bpb import bpb_from_sft, evaluate_bpb

    if cfg.stage == "sft":
        path = data_dir / "validation.jsonl"
        if not path.exists():
            print(f"BPB atlandı: {path} yok", file=sys.stderr)
            return None
        from mozaik.data.sft import SftDataset

        r = bpb_from_sft(
            model,
            SftDataset.from_jsonl(path, seq_len, layout=model.cfg.layout),
            args.batch_size,
            model_device(model),
            args.quiet,
        )
        return {"sources": {"sft": r}, "languages": {}, "total": r}
    if not (data_dir / "validation").exists():
        print(f"BPB atlandı: {data_dir / 'validation'} yok", file=sys.stderr)
        return None
    return evaluate_bpb(
        model,
        data_dir,
        seq_len,
        batch_size=args.batch_size,
        device=model_device(model),
        quiet=args.quiet,
    )


def model_device(model):
    return next(model.parameters()).device


@stop_cleanly()
def main(profile_name: str, argv: list[str] | None = None) -> None:
    from mozaik.eval import evaluate_tasks, measure_speed, run_chat_eval, write_report
    from mozaik.progress import tqdm
    from mozaik.train.samples import BASE_PROMPTS

    profile = PROFILES[profile_name]
    args = _parser(profile).parse_args(argv)
    seed_everything(args.seed)
    cfg, checkpoint = resolve_checkpoint(args)
    print(f"{profile.title}: {checkpoint}")
    gen = load_generator(checkpoint, args.device, args.precision, compile=args.compile)
    model = gen.model
    seq_len = min(args.seq_len or model.cfg.max_seq_len, model.cfg.max_seq_len)
    if seq_len <= 0 or seq_len % model.cfg.block_size:
        raise SystemExit(
            f"--seq-len pozitif ve {model.cfg.block_size}'nın katı olmalı (verilen: {args.seq_len})"
        )
    report = Path(args.report)
    stem = report.with_suffix("")

    bpb = _bpb(model, cfg, Path(args.data or cfg.data), seq_len, args)
    if bpb:
        langs = " · ".join(
            f"{k.upper()} {v['bpb']:.3f}" for k, v in sorted(bpb["languages"].items())
        )
        print(f"BPB: {langs + ' · ' if langs else ''}toplam {bpb['total']['bpb']:.3f}")
        if bpb.get("blocks"):
            from mozaik.eval.report import block_summary_line

            print(block_summary_line(bpb["blocks"]))

    tasks = None
    names = [t for t in args.tasks.split(",") if t]
    if names:
        try:
            tasks = evaluate_tasks(
                model, names, args.limit, gen.device, chat=cfg.stage == "sft", quiet=args.quiet
            )
        except Exception as exc:  # network or dataset format problems should not stop the report
            print(f"testler atlandı: {exc}", file=sys.stderr)

    samples, chat = None, None
    if cfg.stage == "sft":
        if not args.skip_chat:
            chat = run_chat_eval(gen, f"{stem}_chat.jsonl", quiet=args.quiet)
    else:
        samples = []
        for lang, prompt in tqdm(BASE_PROMPTS, desc="örnekler", unit="istem", disable=args.quiet):
            text = gen.complete(prompt, max_bytes=200, seed=args.seed, temperature=0.8)
            samples.append({"lang": lang, "prompt": prompt, "output": text})
        for s in samples:
            print(f"[{s['lang'].upper()}] {s['prompt']}{s['output']}\n")

    speed = measure_speed(gen, prompt_bytes=min(512, seq_len // 2), new_bytes=256, quiet=args.quiet)
    print(
        f"hız: {speed['bytes_per_s']:.0f} bayt/s, ilk bayt {speed['time_to_first_byte_s'] * 1000:.0f} ms"
    )

    write_report(
        report,
        f"{profile.title} · {checkpoint.stem}",
        str(checkpoint),
        bpb,
        tasks,
        chat,
        speed,
        samples=samples,
    )
    report.with_suffix(".json").write_text(
        json.dumps(
            {"bpb": bpb, "tasks": tasks, "speed": speed, "samples": samples},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"rapor: {report}")
