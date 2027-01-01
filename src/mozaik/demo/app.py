"""Gradio demo: text completion with the pilot and base models, chat with the SFT model.

See docs/kullanim/demo.md. Gradio and huggingface_hub are optional (``pip install -e ".[demo]"``);
they are imported only when the page is built or a model is looked up on the Hub.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from mozaik.inference import ChatSession, Generator
from mozaik.tokenizer import BOS_ID, encode


@dataclass(frozen=True)
class ModelSpec:
    """A model the demo can offer."""

    key: str
    label: str
    repo: str  # Hugging Face model repo
    filename: str  # model file in the repo
    chat: bool  # True: chat tab (SFT), False: completion tab


# Base and SFT repos are the planned release names; models appear once their file exists.
MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in (
        ModelSpec(
            "pilot",
            "Mozaik-20M Pilot (base)",
            "bilgicoderteam/Mozaik-20M-Pilot-Base",
            "mozaik-20m-base.pt",
            chat=False,
        ),
        ModelSpec(
            "base",
            "Mozaik-150M (base)",
            "bilgicoderteam/Mozaik-150M-Base",
            "mozaik-150m-base.pt",
            chat=False,
        ),
        ModelSpec(
            "sft",
            "Mozaik-150M Chat (SFT)",
            "bilgicoderteam/Mozaik-150M-Chat",
            "mozaik-150m-chat.pt",
            chat=True,
        ),
    )
}

# Candidate relative paths inside a checkpoints directory (ordered by preference, per PLAN.md).
CHECKPOINT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "pilot": (
        "pilot/mozaik-20m-base.safetensors",
        "pilot/mozaik-20m-base.pt",
        "pilot/model.safetensors",
        "pilot/last.pt",
        "mozaik-20m-base.safetensors",
        "mozaik-20m-base.pt",
    ),
    "base": (
        "base/mozaik-150m-base.safetensors",
        "base/mozaik-150m-base.pt",
        "base/model.safetensors",
        "base/last.pt",
        "mozaik-150m-base.safetensors",
        "mozaik-150m-base.pt",
    ),
    "sft": (
        "sft/mozaik-150m-chat.safetensors",
        "sft/mozaik-150m-chat.pt",
        "sft/model.safetensors",
        "sft/last.pt",
        "mozaik-150m-chat.safetensors",
        "mozaik-150m-chat.pt",
    ),
}

EXAMPLES = [
    "Bir varmış bir yokmuş,",
    "Türkiye'nin en kalabalık şehri",
    "Once upon a time,",
    "The history of mathematics",
]

INTRO = (
    "A tokenizer-free, byte-level, hierarchical Turkish–English language model trained from "
    "scratch. *Mozaik* is Turkish for *mosaic*: the model builds text from its smallest pieces, "
    "bytes."
)

STOP_LABELS = {
    "eos": "Stopped: the model ended the text (`<eos>`).",
    "end": "Stopped: the model ended its turn (`<|end|>`).",
    "limit": "Stopped: the byte limit was reached.",
}


def stop_label(reason: str | None) -> str:
    """Page text for why generation stopped (``Generator.last_stop``)."""
    return STOP_LABELS.get(reason or "", "")


def discover_checkpoints(checkpoint_dir: str | Path) -> dict[str, Path]:
    """Find ``pilot``, ``base`` and ``sft`` model files under ``checkpoint_dir``."""
    root = Path(checkpoint_dir)
    if not root.exists():
        raise SystemExit(f"checkpoint klasörü bulunamadı: {root}")
    found: dict[str, Path] = {}
    for key, candidates in CHECKPOINT_CANDIDATES.items():
        for rel in candidates:
            candidate = root / rel
            if candidate.name == "last.pt" and (candidate.parent / "latest.json").exists():
                from mozaik.train.checkpoint import latest_checkpoint

                candidate = latest_checkpoint(candidate.parent) or candidate
            if candidate.is_file():
                found[key] = candidate
                break
    return found


def download_model(repo: str, filename: str) -> str:
    """Download a model file from the Hugging Face Hub (cached) and return its local path."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise SystemExit('huggingface_hub gerekli: pip install -e ".[demo]"') from e
    return hf_hub_download(repo, filename)


def on_hub(spec: ModelSpec) -> bool:
    """True if the model file is published on the Hub (False when offline or not installed)."""
    try:
        from huggingface_hub import file_exists

        return bool(file_exists(spec.repo, spec.filename))
    except Exception:  # no huggingface_hub, no network, private or missing repo
        return False


class ModelRegistry:
    """Finds the available models and loads each one once, when it is first used.

    ``local`` maps model keys to local files (used instead of the Hub). ``checkpoint_dir``
    scans a checkpoints folder for ``pilot``, ``base`` and ``sft`` files. ``generators`` can
    hold models that are already loaded (tests, notebooks).
    """

    def __init__(
        self,
        local: dict[str, str | Path | None] | None = None,
        use_hub: bool = True,
        load: Callable[[str], Generator] = Generator.load,
        generators: dict[str, Generator] | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        discovered = discover_checkpoints(checkpoint_dir) if checkpoint_dir else {}
        explicit = {k: Path(v) for k, v in (local or {}).items() if v}
        for key, path in explicit.items():
            if key not in MODELS:
                raise ValueError(f"unknown model {key!r}; expected one of {sorted(MODELS)}")
            if not path.exists():
                raise SystemExit(f"model bulunamadı: {path}")
        self.local: dict[str, Path] = {**discovered, **explicit}
        self.load = load
        self.use_hub = use_hub
        self.loaded: dict[str, Generator] = dict(generators or {})
        self._hub_keys: set[str] = {
            key
            for key, spec in MODELS.items()
            if use_hub and key not in self.loaded and key not in self.local and on_hub(spec)
        }
        self._refresh_keys()

    def _refresh_keys(self) -> None:
        self.keys = [
            key
            for key in MODELS
            if key in self.loaded or key in self.local or key in self._hub_keys
        ]

    def set_local(self, key: str, path: str | Path | None) -> None:
        """Register or clear a local model file at runtime (e.g. from the Gradio file picker)."""
        if key not in MODELS:
            raise ValueError(f"unknown model {key!r}; expected one of {sorted(MODELS)}")
        self.loaded.pop(key, None)
        if path:
            p = Path(path)
            if not p.is_file():
                raise ValueError(f"model dosyası bulunamadı: {p}")
            self.local[key] = p
        else:
            self.local.pop(key, None)
        self._refresh_keys()

    def available(self, chat: bool) -> list[ModelSpec]:
        return [MODELS[k] for k in self.keys if MODELS[k].chat == chat]

    def status_markdown(self) -> str:
        """Summary of which models (pilot, base, sft) are currently available."""
        parts = []
        for key, spec in MODELS.items():
            if key in self.local:
                parts.append(f"**{spec.label}**: hazır (`{self.local[key].name}`)")
            elif key in self.loaded:
                parts.append(f"**{spec.label}**: hazır")
            elif key in self._hub_keys:
                parts.append(f"**{spec.label}**: hazır (Hugging Face)")
            else:
                parts.append(f"{spec.label}: dosya yok (seçilemez)")
        return " · ".join(parts)

    def get(self, key: str) -> Generator:
        if key not in self.keys:
            raise ValueError(f"model {key!r} is not available")
        if key not in self.loaded:
            spec = MODELS[key]
            path = self.local.get(key) or download_model(spec.repo, spec.filename)
            self.loaded[key] = self.load(str(path))
        return self.loaded[key]


def stream_completion(
    gen: Generator,
    prompt: str,
    max_bytes: int = 300,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    seed: int | None = None,
) -> Iterator[str]:
    """Yield the prompt followed by the growing continuation, one update per decoded piece."""
    if not prompt.strip():
        yield ""
        return
    text = prompt
    yield text
    for piece in gen.stream(
        [BOS_ID, *encode(prompt)],
        max_bytes,
        seed,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    ):
        text += piece
        yield text


def message_text(content) -> str:
    """Plain text of a Gradio chat message (a string, a text part or a list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, Sequence):
        return "".join(message_text(part) for part in content)
    return ""


def stream_chat(
    gen: Generator,
    message: str,
    history: Sequence[dict],
    system_prompt: str | None = None,
    max_bytes: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    seed: int | None = None,
) -> Iterator[tuple[str, str | None]]:
    """Yield ``(reply so far, stop reason)``; the reason is set only on the last update.

    ``history`` holds earlier ``{"role", "content"}`` messages; old turns are dropped when the
    conversation no longer fits in the context window.
    """
    session = ChatSession(
        gen,
        system_prompt or None,
        max_bytes,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    session.history = [
        {"role": m["role"], "content": message_text(m["content"])}
        for m in history
        if m.get("role") in ("user", "assistant")
    ]
    reply = ""
    for piece in session.ask(message, seed):
        reply += piece
        yield reply, None
    yield reply, session.last_stop


def _seed(value) -> int | None:
    return int(value) if value is not None and value >= 0 else None


def build_demo(models: ModelRegistry, title: str = "Mozaik", allow_file_picker: bool = False):
    """Build the Gradio page (not launched): model selection (pilot/base/sft), generate & chat.

    Only models with an available file can be selected. When ``allow_file_picker`` is True
    (no ``--checkpoint-dir`` given on startup), the page shows file pickers so the user can
    select local ``.pt`` or ``.safetensors`` files for ``pilot``, ``base`` and ``sft``.
    """
    try:
        import gradio as gr
    except ImportError as e:
        raise SystemExit('gradio gerekli: pip install -e ".[demo]"') from e

    def sampling_controls(max_bytes: int):
        with gr.Accordion("Settings", open=False):
            controls = [
                gr.Slider(16, 2048, value=max_bytes, step=16, label="Max new bytes"),
                gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature"),
                gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p"),
                gr.Slider(1.0, 1.5, value=1.1, step=0.05, label="Repetition penalty"),
                gr.Number(value=-1, precision=0, label="Seed (-1 = random)"),
            ]
        return controls

    def _choices(chat: bool) -> tuple[list[tuple[str, str]], str | None]:
        specs = models.available(chat=chat)
        choices = [(s.label, s.key) for s in specs]
        return choices, (specs[-1].key if specs else None)

    def complete(key, prompt, max_bytes, temperature, top_p, repetition_penalty, seed):
        if not key or key not in models.keys or MODELS[key].chat:
            yield "", "No base model (pilot/base) is available. Select a model file first."
            return
        if not prompt.strip():
            yield "", "Please enter a prompt."
            return
        yield prompt, f"Loading {MODELS[key].label}…"
        gen = models.get(key)
        text = prompt
        try:
            for text in stream_completion(
                gen, prompt, int(max_bytes), temperature, top_p, repetition_penalty, _seed(seed)
            ):
                yield text, "Generating…"
        except ValueError as exc:
            yield text, f"Error: {exc}"
            return
        # The queue runs one request at a time, so last_stop belongs to this request.
        yield text, stop_label(gen.last_stop)

    def chat(key, message, history, system, max_bytes, temperature, top_p, rep_penalty, seed):
        history = list(history or [])
        if not key or key not in models.keys or not MODELS[key].chat:
            yield message, history, "No chat model (SFT) is available. Select an SFT file first."
            return
        if not message.strip():
            yield "", history, ""
            return
        shown = [*history, {"role": "user", "content": message}]
        yield "", [*shown, {"role": "assistant", "content": ""}], f"Loading {MODELS[key].label}…"
        gen = models.get(key)
        try:
            for reply, reason in stream_chat(
                gen,
                message,
                history,
                system,
                int(max_bytes),
                temperature,
                top_p,
                rep_penalty,
                _seed(seed),
            ):
                status = stop_label(reason) if reason else "Generating…"
                yield "", [*shown, {"role": "assistant", "content": reply}], status
        except ValueError as exc:
            yield message, history, f"Error: {exc}"

    comp_choices, comp_default = _choices(chat=False)
    chat_choices, chat_default = _choices(chat=True)

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"# {title}\n{INTRO}\n\n[GitHub](https://github.com/nulyx/mozaik)")
        model_status = gr.Markdown(models.status_markdown())

        file_pickers: dict[str, object] = {}
        if allow_file_picker:
            with gr.Accordion("Model dosyaları (Pilot / Base / SFT)", open=not models.keys):
                gr.Markdown(
                    "`--checkpoint-dir` verilmedi. Aşağıdan dosya seçici ile `.pt` veya "
                    "`.safetensors` model dosyalarını seçerek ilgili modelleri etkinleştirebilirsiniz."
                )
                with gr.Row():
                    for key, spec in MODELS.items():
                        initial = str(models.local[key]) if key in models.local else None
                        file_pickers[key] = gr.File(
                            value=initial,
                            file_count="single",
                            file_types=[".pt", ".safetensors"],
                            type="filepath",
                            label=spec.label,
                        )

        with gr.Tab("Generate (Pilot / Base)"):
            gr.Markdown("A base model continues your text; it does not chat.")
            with gr.Row():
                with gr.Column():
                    model = gr.Dropdown(
                        choices=comp_choices,
                        value=comp_default,
                        interactive=bool(comp_choices),
                        label="Model (pilot / base)",
                    )
                    prompt = gr.Textbox(
                        label="Prompt (Turkish or English)",
                        lines=3,
                        interactive=bool(comp_choices),
                    )
                    settings = sampling_controls(300)
                    button = gr.Button(
                        "Generate", variant="primary", interactive=bool(comp_choices)
                    )
                with gr.Column():
                    output = gr.Textbox(label="Output", lines=12)
                    status = gr.Markdown(
                        ""
                        if comp_choices
                        else "No pilot/base model file is loaded yet (unavailable)."
                    )
            gr.Examples([[e] for e in EXAMPLES], inputs=prompt)
            inputs = [model, prompt, *settings]
            button.click(complete, inputs, [output, status], api_name="complete")
            prompt.submit(complete, inputs, [output, status], api_name=False)

        with gr.Tab("Chat (SFT)"):
            with gr.Row():
                with gr.Column(scale=1):
                    chat_model = gr.Dropdown(
                        choices=chat_choices,
                        value=chat_default,
                        interactive=bool(chat_choices),
                        label="Model (sft)",
                    )
                    system = gr.Textbox(
                        label="System prompt",
                        placeholder="Default: the built-in prompt",
                        interactive=bool(chat_choices),
                    )
                    chat_settings = sampling_controls(512)
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="Chat", height=420)
                    message = gr.Textbox(
                        label="Message",
                        placeholder="Type and press Enter",
                        interactive=bool(chat_choices),
                    )
                    chat_status = gr.Markdown(
                        ""
                        if chat_choices
                        else "No SFT chat model file is loaded yet (unavailable)."
                    )
                    clear = gr.Button("Clear")
            chat_inputs = [chat_model, message, chatbot, system, *chat_settings]
            chat_outputs = [message, chatbot, chat_status]
            message.submit(chat, chat_inputs, chat_outputs, api_name="chat")
            clear.click(lambda: ([], ""), None, [chatbot, chat_status], api_name=False)

        if allow_file_picker:

            def _update_files(pilot_file, base_file, sft_file):
                for key, path in (("pilot", pilot_file), ("base", base_file), ("sft", sft_file)):
                    models.set_local(key, path)
                cc, cd = _choices(chat=False)
                sc, sd = _choices(chat=True)
                return (
                    models.status_markdown(),
                    gr.update(choices=cc, value=cd, interactive=bool(cc)),
                    gr.update(interactive=bool(cc)),
                    gr.update(interactive=bool(cc)),
                    "" if cc else "No pilot/base model file is loaded yet (unavailable).",
                    gr.update(choices=sc, value=sd, interactive=bool(sc)),
                    gr.update(interactive=bool(sc)),
                    gr.update(interactive=bool(sc)),
                    "" if sc else "No SFT chat model file is loaded yet (unavailable).",
                )

            picker_inputs = [file_pickers["pilot"], file_pickers["base"], file_pickers["sft"]]
            picker_outputs = [
                model_status,
                model,
                prompt,
                button,
                status,
                chat_model,
                system,
                message,
                chat_status,
            ]
            for picker in picker_inputs:
                picker.change(_update_files, picker_inputs, picker_outputs, api_name=False)

    return demo.queue(default_concurrency_limit=1)
