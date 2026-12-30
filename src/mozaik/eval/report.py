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


def _fmt(value: float | None, spec: str) -> str:
    return "—" if value is None else format(value, spec)


def block_gain_summary(blocks: dict) -> str:
    """One entry per language.

    Word-bounded blocks: the share of word starts at the block start and the filled positions
    per block. Fixed blocks: the estimated gain of word-bounded blocks (upper bound in brackets).
    """
    keys = [k for k in sorted(blocks) if k != "total"] + ["total"]
    parts = []
    for k in keys:
        b = blocks[k]
        name = "toplam" if k == "total" else k.upper()
        wb = b.get("word_blocks")
        if wb is None:
            parts.append(f"{name} {b['aligned']:.0%} blok başında, {b['fill']:.1f} dolu konum")
        else:
            parts.append(
                f"{name} {_fmt(wb['gain'], '.1%')} ({_fmt(wb['gain_upper_bound'], '.1%')})"
            )
    return " · ".join(parts)


def block_summary_line(blocks: dict) -> str:
    """The console line of the block diagnostic (``mozaik-*-evaluate``)."""
    if blocks["total"].get("word_blocks") is None:
        head = "blok tanısı (kelime sınırlı bloklar: kelime başlarının blok başındaki payı, "
        head += "blok başına dolu konum): "
    else:
        head = "blok tanısı (kelime sınırlı blokların tahmini kazancı, parantezde üst sınır): "
    return head + block_gain_summary(blocks)


def _blocks_section(blocks: dict) -> list[str]:
    langs = [k for k in sorted(blocks) if k != "total"] or ["total"]
    names = ["Toplam" if k == "total" else k.upper() for k in langs]
    header = "| Konum | " + " | ".join(f"{n} tümü | {n} kelime başı" for n in names) + " |"
    total = blocks["total"]
    size = total["block_size"]
    word = total.get("word_blocks") is None
    if word:
        intro = [
            f"Bloklar kelime sınırlı: blok, en az {total['min_fill']} konum dolduktan sonraki ilk",
            f"boşlukta kapanır ve {size} konumluk yuvanın kalanı `<pad>` olur. Global model blok",
            "başına bir kez çalışır: bloğun p. baytı, bloğun başından beri gelen p baytı yalnızca",
            "küçük yerel decoder'dan görür. Her belgenin ilk bloğu sayılmaz. Değerler BPB'dir;",
            "boş hücreye hiç bayt düşmedi.",
        ]
    else:
        intro = [
            f"Bloklar sabit {size} bayt: global model {size} baytta bir çalışır ve bloğun p. baytı,",
            "bloğun başından beri gelen p baytı yalnızca küçük yerel decoder'dan görür. Kelime",
            "başlarının bloğun neresine düştüğü rastgele olduğu için kelime başı sütunundaki fark,",
            "sabit blokların maliyetini gösterir. Her belgenin ilk bloğu sayılmaz. Değerler BPB'dir.",
        ]
    lines = [
        "## Blok içi konum (tanı)",
        "",
        *intro,
        "",
        header,
        "|---:|" + "---:|" * (2 * len(langs)),
    ]
    for p in range(size):
        cells = []
        for k in langs:
            cells.append(_fmt(blocks[k]["all"]["bpb"][p], ".3f"))
            cells.append(_fmt(blocks[k]["word_start"]["bpb"][p], ".3f"))
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"- Kelime başı baytları, sayılan baytların {total['word_start_share']:.1%}'i.",
        f"- Blok başına ortalama {total['fill']:.1f} dolu konum ({size} konumluk blokta).",
    ]
    if word:
        lines += [
            f"- Kelime başlarının {total['aligned']:.1%}'i blok başında.",
            f"- Özet: {block_gain_summary(blocks)}.",
        ]
    else:
        wb = total["word_blocks"]
        lines += [
            f"- Kelime başlarının {wb['aligned_fixed']:.1%}'i blok başında; kelime sınırlı",
            f"  bloklarda (en az {wb['min_fill']} konum, {wb['slot']} konumluk yuva)",
            f"  {wb['aligned_word']:.1%}'i olurdu.",
            "- Kelime sınırlı blokların tahmini kazancı (toplam bitte azalma; parantezde bütün kelime",
            f"  başları blok başında olsaydı ulaşılacak üst sınır): {block_gain_summary(blocks)}.",
        ]
    lines += ['- Karar kuralı: `docs/kullanim/degerlendirme.md`, "Blok içi konum tanısı".', ""]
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
        if bpb.get("blocks"):
            lines += _blocks_section(bpb["blocks"])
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
