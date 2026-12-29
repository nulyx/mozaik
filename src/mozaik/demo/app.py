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
            "Mozaik-300M (base)",
            "bilgicoderteam/Mozaik-300M-Base",
            "mozaik-300m-base.pt",
            chat=False,
        ),
        ModelSpec(
            "sft",
            "Mozaik-300M Chat (SFT)",
            "bilgicoderteam/Mozaik-300M-Chat",
            "mozaik-300m-chat.pt",
            chat=True,
        ),
    )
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

    ``local`` maps model keys to local files (used instead of the Hub). ``generators`` can hold
    models that are already loaded (tests, notebooks).
    """

    def __init__(
        self,
        local: dict[str, str | Path] | None = None,
        use_hub: bool = True,
        load: Callable[[str], Generator] = Generator.load,
        generators: dict[str, Generator] | None = None,
    ) -> None:
        self.local = {k: Path(v) for k, v in (local or {}).items() if v}
        for key, path in self.local.items():
            if key not in MODELS:
                raise ValueError(f"unknown model {key!r}; expected one of {sorted(MODELS)}")
            if not path.exists():
                raise SystemExit(f"model bulunamadı: {path}")
        self.load = load
        self.loaded: dict[str, Generator] = dict(generators or {})
        self.keys = [
            key
            for key, spec in MODELS.items()
            if key in self.loaded or key in self.local or (use_hub and on_hub(spec))
        ]

    def available(self, chat: bool) -> list[ModelSpec]:
        return [MODELS[k] for k in self.keys if MODELS[k].chat == chat]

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


def build_demo(models: ModelRegistry, title: str = "Mozaik"):
    """Build the Gradio page (not launched): a completion tab and a chat tab."""
    try:
        import gradio as gr
    except ImportError as e:
        raise SystemExit('gradio gerekli: pip install -e ".[demo]"') from e

    completion_models = models.available(chat=False)
    chat_models = models.available(chat=True)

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

    def model_choice(specs: list[ModelSpec]):
        return gr.Dropdown(
            [(s.label, s.key) for s in specs],
            value=specs[-1].key,  # the largest available model
            label="Model",
        )

    def complete(key, prompt, max_bytes, temperature, top_p, repetition_penalty, seed):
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

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"# {title}\n{INTRO}\n\n[GitHub](https://github.com/nulyx/mozaik)")

        with gr.Tab("Generate"):
            if completion_models:
                gr.Markdown("A base model continues your text; it does not chat.")
                with gr.Row():
                    with gr.Column():
                        model = model_choice(completion_models)
                        prompt = gr.Textbox(label="Prompt (Turkish or English)", lines=3)
                        settings = sampling_controls(300)
                        button = gr.Button("Generate", variant="primary")
                    with gr.Column():
                        output = gr.Textbox(label="Output", lines=12)
                        status = gr.Markdown()
                gr.Examples([[e] for e in EXAMPLES], inputs=prompt)
                inputs = [model, prompt, *settings]
                button.click(complete, inputs, [output, status], api_name="complete")
                prompt.submit(complete, inputs, [output, status], api_name=False)
            else:
                gr.Markdown("No base model is available.")

        with gr.Tab("Chat"):
            if chat_models:
                with gr.Row():
                    with gr.Column(scale=1):
                        chat_model = model_choice(chat_models)
                        system = gr.Textbox(
                            label="System prompt", placeholder="Default: the built-in prompt"
                        )
                        chat_settings = sampling_controls(512)
                    with gr.Column(scale=2):
                        chatbot = gr.Chatbot(label="Chat", height=420)
                        message = gr.Textbox(label="Message", placeholder="Type and press Enter")
                        chat_status = gr.Markdown()
                        clear = gr.Button("Clear")
                chat_inputs = [chat_model, message, chatbot, system, *chat_settings]
                chat_outputs = [message, chatbot, chat_status]
                message.submit(chat, chat_inputs, chat_outputs, api_name="chat")
                clear.click(lambda: ([], ""), None, [chatbot, chat_status], api_name=False)
            else:
                gr.Markdown(
                    "The chat model (Mozaik-300M Chat) has not been released yet. It will "
                    "appear here once it is trained."
                )
    return demo.queue(default_concurrency_limit=1)
