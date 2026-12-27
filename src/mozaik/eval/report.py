"""Markdown evaluation report (written in Turkish, like all project documents)."""

from __future__ import annotations

from datetime import date
from pathlib import Path


def _bpb_table(bpb: dict) -> list[str]:
    lines = ["| Kaynak | BPB | Bayt |", "|---|---:|---:|"]
    for name, r in sorted(bpb.get("sources", {}).items()):
        lines.append(f"| {name} | {r['bpb']:.3f} | {r['bytes']:,} |")
    for lang, r in sorted(bpb.get("languages", {}).items()):
        lines.append(f"| **{lang.upper()}** | **{r['bpb']:.3f}** | {r['bytes']:,} |")
    if "total" in bpb:
        lines.append(f"| **Toplam** | **{bpb['total']['bpb']:.3f}** | {bpb['total']['bytes']:,} |")
    return lines


def write_report(
    path: str | Path,
    model_name: str,
    checkpoint: str,
    bpb: dict | None = None,
    tasks: dict | None = None,
    chat: list[dict] | None = None,
    speed: dict | None = None,
    chat_examples: int = 6,
    samples: list[dict] | None = None,
) -> Path:
    lines = [
        f"# Değerlendirme raporu: {model_name}",
        "",
        f"- Tarih: {date.today().isoformat()}",
        f"- Checkpoint: `{checkpoint}`",
        "",
    ]
    if bpb:
        lines += [
            "## Bayt başına bit (BPB)",
            "",
            "Düşük değer daha iyidir.",
            "",
            *_bpb_table(bpb),
            "",
        ]
    if tasks:
        lines += [
            "## Çoktan seçmeli testler",
            "",
            "| Test | Dil | Doğruluk | Rastgele | Örnek |",
            "|---|---|---:|---:|---:|",
        ]
        for name, r in tasks.items():
            lines.append(
                f"| {name} | {r['lang']} | {r['accuracy']:.1%} | {r['random']:.1%} | {r['n']} |"
            )
        lines.append("")
    if speed:
        lines += [
            "## Hız ve bellek",
            "",
            "| Ölçüt | Değer |",
            "|---|---:|",
            f"| Cihaz / hassasiyet | {speed['device']} / {speed['dtype']} |",
            f"| Üretim hızı | {speed['bytes_per_s']:.0f} bayt/s |",
            f"| İlk bayta kadar süre | {speed['time_to_first_byte_s'] * 1000:.0f} ms |",
            f"| Önbellek | {speed['cache_mb']:.1f} MB |",
            f"| Ağırlıklar | {speed['weights_mb']:.0f} MB |",
        ]
        if speed.get("peak_gpu_mb"):
            lines.append(f"| En yüksek GPU belleği | {speed['peak_gpu_mb']:.0f} MB |")
        lines.append("")
    if samples:
        lines += ["## Örnek metinler", "", "İstem **kalın**, devamı modelin.", ""]
        for row in samples:
            text = row["output"].replace("\n", " ⏎ ")
            lines.append(f"- [{row['lang'].upper()}] **{row['prompt']}**{text}")
        lines.append("")
    if chat:
        lines += ["## Sohbet örnekleri", ""]
        by_lang: dict[str, list[dict]] = {}
        for row in chat:
            by_lang.setdefault(row["lang"], []).append(row)
        for lang, rows in by_lang.items():
            for row in rows[: chat_examples // max(len(by_lang), 1)]:
                answer = row["answer"].strip().replace("\n", "\n> ")
                lines += [
                    f"**[{lang.upper()} · {row['category']}] {row['question']}**",
                    "",
                    f"> {answer}",
                    "",
                ]
        lines.append(f"Tüm cevaplar: {len(chat)} soru, JSONL dosyasında.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
