"""Gradio demo for text completion (docs/kullanim/demo.md).

Gradio and huggingface_hub are optional (``pip install -e ".[demo]"``); they are imported only
when the page is built or the model is downloaded.
"""

from __future__ import annotations

from collections.abc import Iterator

from mozaik.inference import Generator
from mozaik.tokenizer import BOS_ID, encode

DEFAULT_REPO = "bilgicoderteam/Mozaik-20M-Pilot-Base"
DEFAULT_FILE = "mozaik-20m-base.pt"

EXAMPLES = [
    "Bir varmış bir yokmuş,",
    "Türkiye'nin en kalabalık şehri",
    "Once upon a time,",
    "The history of mathematics",
]

INTRO = (
    "A tokenizer-free, byte-level, hierarchical Turkish–English language model trained from "
    "scratch. *Mozaik* is Turkish for *mosaic*: the model builds text from its smallest pieces, "
    "bytes. A base model continues your text; it does not chat."
)


STOP_LABELS = {
    "eos": "Stopped: the model ended the text (`<eos>`).",
    "end": "Stopped: the model ended its turn (`<|end|>`).",
    "limit": "Stopped: the byte limit was reached.",
}


def stop_label(reason: str | None) -> str:
    """Page text for why generation stopped (``Generator.last_stop``)."""
    return STOP_LABELS.get(reason or "", "")


def download_model(repo: str = DEFAULT_REPO, filename: str = DEFAULT_FILE) -> str:
    """Download a model file from the Hugging Face Hub (cached) and return its local path."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise SystemExit('huggingface_hub gerekli: pip install -e ".[demo]"') from e
    return hf_hub_download(repo, filename)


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


def build_demo(gen: Generator, title: str = "Mozaik"):
    """Build the Gradio page (not launched)."""
    try:
        import gradio as gr
    except ImportError as e:
        raise SystemExit('gradio gerekli: pip install -e ".[demo]"') from e

    def complete(prompt, max_bytes, temperature, top_p, repetition_penalty, seed):
        seed = int(seed) if seed is not None and seed >= 0 else None
        if not prompt.strip():
            yield "", "Please enter a prompt."
            return
        text = prompt
        for text in stream_completion(
            gen, prompt, int(max_bytes), temperature, top_p, repetition_penalty, seed
        ):
            yield text, "Generating…"
        # The queue runs one request at a time, so last_stop belongs to this request.
        yield text, stop_label(gen.last_stop)

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"# {title}\n{INTRO}\n\n[GitHub](https://github.com/nulyx/mozaik)")
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(label="Prompt (Turkish or English)", lines=3)
                with gr.Accordion("Settings", open=False):
                    max_bytes = gr.Slider(16, 1024, value=300, step=16, label="Max new bytes")
                    temperature = gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature")
                    top_p = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p")
                    repetition_penalty = gr.Slider(
                        1.0, 1.5, value=1.1, step=0.05, label="Repetition penalty"
                    )
                    seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
                button = gr.Button("Generate", variant="primary")
            with gr.Column():
                output = gr.Textbox(label="Output", lines=12)
                status = gr.Markdown()
        gr.Examples([[e] for e in EXAMPLES], inputs=prompt)
        inputs = [prompt, max_bytes, temperature, top_p, repetition_penalty, seed]
        button.click(complete, inputs, [output, status], api_name="complete")
        prompt.submit(complete, inputs, [output, status], api_name=False)
    return demo.queue(default_concurrency_limit=1)
