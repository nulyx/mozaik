"""Registry of pretraining sources (see docs/tasarim/veri.md).

``full_bytes`` are *unique* bytes for the base run (Mozaik-150M, ~13.5B bytes seen) and
``epochs`` says how many times a source is seen there; the sampling weight of a source is
``full_bytes * epochs``. A source with ``full_bytes == 0`` is not part of the base run.

The pilot keeps its own, frozen mixture (``pilot_weight``: the seen bytes of the original
~26.7B-byte plan), scaled to ``PILOT_TOTAL_BYTES`` with no repetition, so that every pilot is
trained on the same data as the published pilot v2.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import IO

GB = 1_000_000_000
MB = 1_000_000

PILOT_TOTAL_BYTES = 2 * GB


def _text(row: dict) -> str:
    return row.get("text") or ""


def _forum(row: dict) -> str:
    texts = row.get("texts") or []
    return "\n\n".join(t for t in texts if isinstance(t, str))


def _recipe(row: dict) -> str:
    name = row.get("recipe_name") or ""
    ingredients = row.get("ingredients") or row.get("raw_ingredients") or []
    steps = row.get("steps") or row.get("raw_steps") or []
    if isinstance(ingredients, str):
        ingredients = [ingredients]
    if isinstance(steps, str):
        steps = [steps]
    parts = [name, "", "Malzemeler:", *[f"- {i}" for i in ingredients], "", "Hazırlanışı:"]
    parts += [f"{n}. {s}" for n, s in enumerate(steps, 1)]
    return "\n".join(parts).strip()


@dataclass(frozen=True)
class Source:
    """One pretraining source."""

    name: str
    hf_id: str
    lang: str  # "tr" or "en"
    full_bytes: int  # unique bytes in the base run; 0: not used by the base run
    epochs: int = 1
    config: str | None = None
    split: str = "train"
    formatter: Callable[[dict], str] = _text
    columns: tuple[str, ...] | None = None
    min_quality: float | None = None  # optional filter on a "quality_score" column
    strip_gutenberg: bool = False
    synthetic: bool = False
    data_dir: str | None = None
    extra: dict = field(default_factory=dict)
    pilot_weight: int = 0  # share in the frozen pilot mixture; 0: not used by the pilot

    @property
    def seen_bytes(self) -> int:
        return self.full_bytes * self.epochs

    def target_bytes(self, target: str) -> int:
        """Unique bytes to collect for ``target`` ("pilot" or "base")."""
        if target in ("base", "full"):  # "full": old name of "base"
            return self.full_bytes
        if target == "pilot":
            return int(self.pilot_weight * PILOT_TOTAL_BYTES / total_pilot_weight())
        raise ValueError(f"unknown target {target!r}")

    def used_by(self, target: str) -> bool:
        """Whether ``target`` ("pilot" or "base") trains on this source."""
        if target in ("base", "full"):
            return self.full_bytes > 0
        if target == "pilot":
            return self.pilot_weight > 0
        raise ValueError(f"unknown target {target!r}")

    def epochs_for(self, target: str) -> int:
        return self.epochs if target in ("base", "full") else 1


OZENLI = "turkish-nlp-suite/OzenliDerlem"
FORUMS = (
    "donanimarsivi",
    "donanimhaber",
    "forumum",
    "iyinet",
    "kadinlarklubu",
    "memurlar",
    "tahribat",
    "technopatsosyal",
    "turkiyeforum",
    "wardom",
    "wmaraci",
)

# Base run (Mozaik-150M): ~13.5B bytes seen, half Turkish, half English. Only the best sources
# are kept; every English source is seen once. Sources with ``full_bytes=0`` are kept for the
# frozen pilot mixture only (docs/tasarim/veri.md explains the choice).
SOURCES: tuple[Source, ...] = (
    # Turkish (50%): ~4.9 GB unique, ~6.76B bytes seen
    Source(
        "fineweb2_hq_tr",
        "epfml/FineWeb2-HQ",
        "tr",
        2 * GB,
        1,
        "tur_Latn",
        columns=("text",),
        pilot_weight=int(4.7 * GB),
    ),
    Source("wiki_tr", "BILGEM-AI/BILGE-Wiki-Tr-Plus", "tr", 800 * MB, 2, pilot_weight=1600 * MB),
    Source(
        "finepdfs_edu_tr",
        "HuggingFaceFW/finepdfs-edu",
        "tr",
        900 * MB,
        2,
        "tur_Latn",
        columns=("text",),
        pilot_weight=1800 * MB,
    ),
    Source("havadis", "turkish-nlp-suite/Havadis", "tr", 0, pilot_weight=1 * GB),
    # ForumSohbetleri has one config per forum; all are read round-robin.
    Source(
        "forum_tr",
        "turkish-nlp-suite/ForumSohbetleri",
        "tr",
        0,
        1,
        "donanimhaber",
        formatter=_forum,
        # Read as plain JSON lines: a few threads are over 1 MiB, which pyarrow cannot parse.
        extra={"configs": FORUMS, "raw_jsonl": True},
        pilot_weight=1 * GB,
    ),
    # OzenliDerlem: one config per subset (config names = folder names on the Hub).
    Source("ozenli_kultur", OZENLI, "tr", 485 * MB, 1, "KulturHaritasi", pilot_weight=485 * MB),
    Source("ozenli_tekno", OZENLI, "tr", 0, 1, "TeknoYazilar", pilot_weight=373 * MB),
    Source("ozenli_gezi", OZENLI, "tr", 0, 1, "GeziNotlari", pilot_weight=173 * MB),
    Source("ozenli_bilim", OZENLI, "tr", 97 * MB, 2, "PopulerBilim", pilot_weight=194 * MB),
    Source("ozenli_kose", OZENLI, "tr", 60 * MB, 1, "YazarinKaleminden", pilot_weight=60 * MB),
    Source("ozenli_masal", OZENLI, "tr", 9 * MB, 2, "MasalMasal", pilot_weight=18 * MB),
    Source(
        "wikisource_tr",
        "wikimedia/wikisource",
        "tr",
        50 * MB,
        2,
        "20231201.tr",
        pilot_weight=100 * MB,
    ),
    Source(
        "bilge_stories",
        "BILGEM-AI/BILGE-Synthetic-Stories",
        "tr",
        0,
        synthetic=True,
        pilot_weight=900 * MB,
    ),
    Source(
        "bilge_math",
        "BILGEM-AI/BILGE-Synthetic-Math",
        "tr",
        500 * MB,
        1,
        synthetic=True,
        pilot_weight=1000 * MB,
    ),
    Source(
        "recipes_tr",
        "Ethosoft/Turkish-Recipe-Corpus",
        "tr",
        0,
        1,
        "structured",
        formatter=_recipe,
        pilot_weight=60 * MB,
    ),
    # English (50%): ~6.75 GB, every byte seen once
    Source(
        "fineweb_edu_en",
        "HuggingFaceFW/fineweb-edu",
        "en",
        3 * GB,
        1,
        "sample-10BT",
        columns=("text",),
        pilot_weight=int(6.5 * GB),
    ),
    Source(
        "cosmopedia_en",
        "HuggingFaceTB/cosmopedia",
        "en",
        1250 * MB,
        1,
        "openstax",
        synthetic=True,
        extra={
            "configs": (
                "openstax",
                "khanacademy",
                "wikihow",
                "stories",
                "stanford",
                "auto_math_text",
            )
        },
        pilot_weight=int(2.5 * GB),
    ),
    Source(
        "wiki_en",
        "wikimedia/wikipedia",
        "en",
        1500 * MB,
        1,
        "20231101.en",
        pilot_weight=2 * GB,
    ),
    Source(
        "gutenberg_en",
        "manu/project_gutenberg",
        "en",
        500 * MB,
        1,
        split="en",
        strip_gutenberg=True,
        pilot_weight=int(1.3 * GB),
    ),
    Source(
        "finemath_en",
        "HuggingFaceTB/finemath",
        "en",
        500 * MB,
        1,
        "finemath-4plus",
        columns=("text",),
        pilot_weight=1 * GB,
    ),
)

SOURCES_BY_NAME = {s.name: s for s in SOURCES}

# High-quality sources boosted during the WSD cooldown (decay) phase (docs/tasarim/veri.md).
COOLDOWN_SOURCES: frozenset[str] = frozenset(
    {
        "wiki_tr",
        "finepdfs_edu_tr",
        "ozenli_bilim",
        "wikisource_tr",
        "bilge_math",
        "wiki_en",
        "cosmopedia_en",
        "finemath_en",
    }
)


def cooldown_weights(
    base_weights: dict[str, float],
    langs: dict[str, str],
    boost: float = 2.0,
    high_quality: frozenset[str] = COOLDOWN_SOURCES,
) -> dict[str, float]:
    """Boost high-quality sources while preserving each language's total weight share."""
    if boost <= 1.0 or not base_weights:
        return dict(base_weights)
    orig_by_lang: dict[str, float] = {}
    boosted: dict[str, float] = {}
    boosted_by_lang: dict[str, float] = {}
    for name, w in base_weights.items():
        if w <= 0:
            continue
        lang = langs.get(name, "_")
        orig_by_lang[lang] = orig_by_lang.get(lang, 0.0) + w
        bw = w * boost if name in high_quality else w
        boosted[name] = bw
        boosted_by_lang[lang] = boosted_by_lang.get(lang, 0.0) + bw
    return {
        name: bw * (orig_by_lang[langs.get(name, "_")] / boosted_by_lang[langs.get(name, "_")])
        for name, bw in boosted.items()
    }


def total_seen_bytes() -> int:
    """Bytes the base run sees (repetitions included)."""
    return sum(s.seen_bytes for s in SOURCES)


def total_pilot_weight() -> int:
    return sum(s.pilot_weight for s in SOURCES)


def get_sources(names: list[str] | None = None, target: str | None = None) -> list[Source]:
    """Sources by name (default: all), limited to those ``target`` uses when it is given."""
    if not names:
        return [s for s in SOURCES if target is None or s.used_by(target)]
    unknown = [n for n in names if n not in SOURCES_BY_NAME]
    if unknown:
        raise KeyError(f"unknown sources: {unknown}; known: {sorted(SOURCES_BY_NAME)}")
    if target is not None:
        unused = [n for n in names if not SOURCES_BY_NAME[n].used_by(target)]
        if unused:
            raise KeyError(f"sources not used by target {target!r}: {unused}")
    return [SOURCES_BY_NAME[n] for n in names]


SHUFFLE_BYTES = 64 * 2**20  # text held for shuffling while streaming one source


def _value_bytes(value) -> int:
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, (list, tuple)):
        return sum(_value_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(_value_bytes(item) for item in value.values())
    return 0


def _row_bytes(row: dict) -> int:
    return max(1, _value_bytes(row))


def byte_shuffle(rows: Iterable[dict], max_bytes: int, seed: int = 42) -> Iterator[dict]:
    """Shuffle a stream with a buffer of at most ``max_bytes`` of text (at least one row).

    A buffer of a fixed number of rows holds gigabytes when rows are whole books or PDFs; this
    one holds many short rows and few long ones.
    """
    rng = random.Random(seed)
    buffer: list[dict] = []
    size = 0
    for row in rows:
        buffer.append(row)
        size += _row_bytes(row)
        while buffer and size > max_bytes:
            i = rng.randrange(len(buffer))
            buffer[i], buffer[-1] = buffer[-1], buffer[i]
            out = buffer.pop()
            size -= _row_bytes(out)
            yield out
    rng.shuffle(buffer)
    yield from buffer


def jsonl_rows(
    open_file: Callable[[str], IO[bytes]], paths: list[str], seed: int = 42
) -> Iterator[dict]:
    """Rows of JSON lines files, read line by line with Python's JSON parser (file order shuffled).

    pyarrow's JSON reader, which ``datasets`` uses, rejects any line of 1 MiB or more, whatever
    the block size; one such line stops the whole file. ForumSohbetleri has a few threads that
    long (thousands of messages).
    """
    paths = sorted(paths)
    random.Random(seed).shuffle(paths)
    for path in paths:
        with open_file(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def _hub_jsonl_rows(
    source: Source, folder: str, seed: int, revision=None
) -> Iterator[dict]:  # pragma: no cover
    from huggingface_hub import HfApi, HfFileSystem

    files = HfApi().list_repo_files(source.hf_id, repo_type="dataset", revision=revision)
    paths = [f for f in files if f.startswith(f"{folder}/") and f.endswith(".jsonl")]
    if not paths:
        raise FileNotFoundError(f"{source.hf_id}: {folder}/*.jsonl yok")
    fs = HfFileSystem()
    yield from jsonl_rows(
        lambda p: fs.open(f"datasets/{source.hf_id}@{revision or 'main'}/{p}", "rb"), paths, seed
    )


def stream_rows(
    source: Source, seed: int = 42, revision=None
) -> Iterator[dict]:  # pragma: no cover - network
    """Stream rows of a source from the Hugging Face Hub, shuffled.

    ``datasets`` shuffles the file order (with a 256-row buffer); rows are shuffled further with
    :func:`byte_shuffle`, whose buffer is bounded by size, not by row count.
    """
    from datasets import load_dataset

    configs = source.extra.get("configs") or (source.config,)
    streams = []
    for config in configs:
        if source.extra.get("raw_jsonl"):  # config = folder of .jsonl files on the Hub
            rows = _hub_jsonl_rows(source, config, seed, revision)
            streams.append(byte_shuffle(rows, SHUFFLE_BYTES // len(configs), seed))
            continue
        kwargs = {"split": source.split, "streaming": True, "revision": revision}
        if source.data_dir:
            kwargs["data_dir"] = source.data_dir
        if source.columns:
            kwargs["columns"] = list(source.columns)
        try:
            ds = load_dataset(source.hf_id, config, **kwargs)
        except (TypeError, ValueError):
            kwargs.pop("columns", None)
            ds = load_dataset(source.hf_id, config, **kwargs)
        # File order, plus a small row buffer: smaller buffers make ``datasets`` much slower.
        ds = ds.shuffle(seed=seed, buffer_size=256)
        streams.append(byte_shuffle(ds, SHUFFLE_BYTES // len(configs), seed))
    # Round-robin across configs so that every subset is represented.
    while streams:
        for it in list(streams):
            try:
                yield next(it)
            except StopIteration:
                streams.remove(it)


def stream_texts(
    source: Source, seed: int = 42, revision=None
) -> Iterator[str]:  # pragma: no cover - network
    for row in stream_rows(source, seed, revision):
        if source.min_quality is not None and row.get("quality_score", 1.0) < source.min_quality:
            continue
        text = source.formatter(row)
        if text:
            yield text
