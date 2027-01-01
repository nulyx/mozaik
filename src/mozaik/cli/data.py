"""``scripts/data/download.py`` and ``scripts/data/process.py``: two separate data steps.

1. download: stream sources from the Hugging Face Hub into raw files (``data/raw/<target>``).
2. process: clean, deduplicate and write training data (``data/<target>``) from the raw files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mozaik.cli import RESUME_NOTE, add_common_args, stop_cleanly

TARGETS = {
    "pilot": "pilot: ~2 GB, 50% TR / 50% EN (pilot model)",
    "base": "base: ~13.5 GB seen, 50% TR / 50% EN (base model)",
    "sft": "sft: ~50k chat conversations (SFT model)",
}


def _target_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--target",
        required=True,
        choices=[*TARGETS, "full"],  # "full": old name of "base"
        help="; ".join(TARGETS.values()).replace("%", "%%"),  # argparse formats help with %
    )


def _parse(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    args = parser.parse_args(argv)
    if args.target == "full":
        print("uyarı: --target full artık --target base; base kullanılıyor", file=sys.stderr)
        args.target = "base"
    return args


def _raw_dir_arg(parser: argparse.ArgumentParser, help_text: str) -> None:
    parser.add_argument("--raw-dir", help=help_text + " (default: data/raw/<target>)")


def _names(text: str) -> list[str] | None:
    return [s for s in text.split(",") if s] or None


def _gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


@stop_cleanly(RESUME_NOTE)
def download_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="1. adım: kaynakları Hugging Face'ten akışla indirir ve ham dosyalara yazar. "
        "Ön eğitimde --process-to ile tamamlanan kaynaklar işlenebilir."
    )
    _target_arg(parser)
    _raw_dir_arg(parser, "where to write the raw files, e.g. a mounted Google Drive folder")
    parser.add_argument("--sources", default="", help="comma-separated source names (default: all)")
    parser.add_argument(
        "--overfetch",
        type=float,
        help="download this many times the target, since processing drops text "
        "(default: 1.4; sft 1.2)",
    )
    parser.add_argument(
        "--validation-bytes", type=int, default=1_000_000, help="held-out bytes per source"
    )
    parser.add_argument(
        "--force", action="store_true", help="download again even if a raw file exists"
    )
    parser.add_argument("--download-workers", type=int, default=1)
    parser.add_argument("--max-ram-gb", type=float)
    parser.add_argument("--part-mib", type=int, default=64)
    parser.add_argument("--compression", choices=["gzip", "zstd"], default="gzip")
    parser.add_argument("--compression-level", type=int, default=1)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--adaptive-overfetch", action="store_true")
    parser.add_argument(
        "--process-to", help="process completed pretraining sources while downloading"
    )
    add_common_args(parser)
    args = _parse(parser, argv)
    raw_dir = args.raw_dir or f"data/raw/{args.target}"
    from mozaik.data.parts import DownloadOptions

    options = DownloadOptions(
        args.part_mib << 20,
        args.compression,
        args.compression_level,
        args.retries,
        args.seed,
        args.timeout,
        args.adaptive_overfetch,
        args.download_workers,
        args.max_ram_gb,
    )
    if args.target == "sft" and (args.process_to or args.adaptive_overfetch):
        parser.error("--process-to and --adaptive-overfetch are pretraining options")

    def ready(name):
        from mozaik.data.prepare import prepare_pretraining
        from mozaik.data.raw import raw_texts

        if args.force:
            (Path(args.process_to) / f"{name}.done").unlink(missing_ok=True)
        prepare_pretraining(
            args.process_to,
            args.target,
            [name],
            raw_texts(raw_dir),
            args.validation_bytes,
            quiet=args.quiet,
            session=session,
        )

    print(f"indirme: {TARGETS[args.target]} → {raw_dir}")

    from mozaik.data.raw import DEFAULT_OVERFETCH, download_pretraining, download_sft

    if args.target == "sft":
        report = download_sft(
            raw_dir,
            _names(args.sources),
            overfetch=args.overfetch or 1.2,
            options=options,
            force=args.force,
            quiet=args.quiet,
        )
        total = sum(s["conversations"] for s in report["sources"].values())
        print(f"bitti: {total:,} konuşma, {len(report['sources'])} kaynak")
    else:
        from contextlib import closing, nullcontext

        from mozaik.data.dedup import DiskDeduplicator

        # A forced rebuild must exclude each replaced source's old keys.
        with (
            closing(DiskDeduplicator())
            if args.process_to and not args.force
            else nullcontext() as session
        ):
            report = download_pretraining(
                raw_dir,
                args.target,
                _names(args.sources),
                validation_bytes=args.validation_bytes,
                overfetch=args.overfetch or DEFAULT_OVERFETCH,
                options=options,
                on_ready=ready if args.process_to else None,
                force=args.force,
                quiet=args.quiet,
            )
        by_lang: dict[str, int] = {}
        for s in report["sources"].values():
            by_lang[s["lang"]] = by_lang.get(s["lang"], 0) + s.get("bytes", 0)
        print(
            "bitti: "
            + " · ".join(f"{k.upper()} {_gb(v)}" for k, v in sorted(by_lang.items(), reverse=True))
        )
    exhausted = [k for k, s in report["sources"].items() if s.get("exhausted") and "error" not in s]
    if exhausted:
        print(f"not: bu kaynaklar hedeften önce bitti (veri seti küçük): {', '.join(exhausted)}")
    from mozaik.data.raw import missing_sources

    wanted = _names(args.sources)
    failed = {
        k: s["error"]
        for k, s in report["sources"].items()
        if "error" in s and (not wanted or k in wanted)
    }
    missing = missing_sources(raw_dir, args.target)
    if wanted:
        missing = [n for n in missing if n in wanted]
    problems = sorted(
        set(missing)
        | {
            k
            for k in failed
            if k in missing or args.force or (Path(raw_dir) / k / "progress.json").exists()
        }
    )
    if problems:
        print(f"\nHATA: {len(problems)} kaynak inmedi:", file=sys.stderr)
        for name in problems:
            print(f"  {name}: {failed.get(name, 'indirilmedi')}", file=sys.stderr)
        print("Aynı komutu yeniden çalıştırın: inen kaynaklar atlanır.", file=sys.stderr)
        raise SystemExit(1)
    if args.process_to:
        print(f"işlenmiş veri: {args.process_to}")
        return
    print(
        f"sonraki adım: python scripts/data/process.py --target {args.target} --raw-dir {raw_dir}"
    )


@stop_cleanly(RESUME_NOTE)
def process_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="2. adım: ham dosyaları temizler, tekrarları ayıklar, train/val ayırır ve "
        "eğitim verisini yazar. İnternet gerekmez."
    )
    _target_arg(parser)
    _raw_dir_arg(parser, "raw files from download.py")
    parser.add_argument(
        "--data-dir",
        "--out",
        dest="data_dir",
        help="where to write the training data, e.g. a mounted Google Drive folder (default: data/<target>)",
    )
    parser.add_argument(
        "--sources", default="", help="comma-separated source names (default: all downloaded)"
    )
    parser.add_argument(
        "--validation-bytes", type=int, default=1_000_000, help="held-out bytes per source"
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="processes for cleaning and deduplication (default: every CPU core; "
        "the output is the same for any number)",
    )
    parser.add_argument(
        "--identity-count", type=int, default=1500, help="identity conversations (sft)"
    )
    parser.add_argument(
        "--force", action="store_true", help="process again sources that are already done"
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="process the downloaded sources even if some are missing (changes the mixture)",
    )
    add_common_args(parser)
    args = _parse(parser, argv)
    raw_dir = args.raw_dir or f"data/raw/{args.target}"
    out = args.data_dir or f"data/{args.target}"

    from mozaik.data.raw import available_sources, missing_sources, raw_conversations, raw_texts

    available = available_sources(raw_dir)
    if args.target != "sft":  # raw files of sources the target no longer uses are left alone
        from mozaik.data.raw import expected_sources

        used = set(expected_sources(args.target))
        unused = [n for n in available if n not in used]
        if unused:
            print(f"not: {args.target} bu kaynakları kullanmıyor: {', '.join(unused)}")
        available = [n for n in available if n in used]
    wanted = _names(args.sources)
    names = [n for n in (wanted or available) if n in available]
    missing = sorted(set(wanted)) if wanted else missing_sources(raw_dir, args.target)
    missing = [n for n in missing if n not in available]
    if missing and not args.allow_missing:
        raise SystemExit(
            f"HATA: ham dosyası olmayan kaynaklar: {', '.join(missing)}\n"
            f"Önce indirin: python scripts/data/download.py --target {args.target} --raw-dir {raw_dir}\n"
            "(Eksik kaynaklarla işlemek karışımı bozar; yine de istiyorsanız --allow-missing.)"
        )
    if missing:
        print(
            f"uyarı: ham dosyası olmayan kaynaklar atlandı: {', '.join(missing)}", file=sys.stderr
        )
    if not names:
        raise SystemExit(
            f"{raw_dir} içinde ham dosya yok: önce scripts/data/download.py --target {args.target}"
        )
    from mozaik.data.parallel import available_memory, resolve_workers

    try:  # SFT data is small and processed in one process
        workers = 1 if args.target == "sft" else resolve_workers(args.workers, available_memory())
    except ValueError as exc:
        raise SystemExit(f"HATA: {exc}") from None
    note = "" if args.target == "sft" else f" · {workers} işçi"
    print(f"işleme: {TARGETS[args.target]} · {len(names)} kaynak{note} · {raw_dir} → {out}")
    if args.force and args.target != "sft":
        for name in names:
            Path(out, f"{name}.done").unlink(missing_ok=True)

    if args.target == "sft":
        from mozaik.data.prepare import prepare_sft

        report = prepare_sft(
            out,
            names,
            raw_conversations(raw_dir),
            identity_count=args.identity_count,
            seed=args.seed,
            quiet=args.quiet,
        )
        print(f"bitti: {report['train']:,} eğitim, {report['validation']:,} doğrulama konuşması")
    else:
        from mozaik.data.prepare import prepare_pretraining

        report = prepare_pretraining(
            out,
            args.target,
            names,
            raw_texts(raw_dir),
            validation_bytes=args.validation_bytes,
            quiet=args.quiet,
            workers=workers,
        )
        seen: dict[str, int] = {}
        for s in report["sources"].values():
            seen[s["lang"]] = seen.get(s["lang"], 0) + s["seen_bytes"]
        total = sum(seen.values()) or 1
        print(
            "bitti, eğitimde görülecek: "
            + " · ".join(
                f"{k.upper()} {_gb(v)} (%{100 * v / total:.0f})"
                for k, v in sorted(seen.items(), reverse=True)
            )
        )
    short = [k for k, s in report["sources"].items() if s.get("short")]
    downloaded = _download_report(raw_dir)
    small = [k for k in short if downloaded.get(k, {}).get("exhausted")]
    more = [k for k in short if k not in small]
    if small:
        print(
            f"not: bu kaynakların tamamı kullanıldı (veri seti hedeften küçük): {', '.join(small)}"
        )
    if more:
        print(
            f"uyarı: hedefin altında kalan kaynaklar: {', '.join(more)}. Daha fazla indirmek için:\n"
            f"  python scripts/data/download.py --target {args.target} --sources {','.join(more)} "
            "--force --overfetch 2.0\n"
            f"  python scripts/data/process.py --target {args.target} --sources {','.join(more)} "
            "--force",
            file=sys.stderr,
        )
    print(f"veri hazır: {out}")


def _download_report(raw_dir: str) -> dict:
    import json

    path = Path(raw_dir) / "download.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("sources", {})
