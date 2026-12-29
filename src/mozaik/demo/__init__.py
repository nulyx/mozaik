"""Demo: a Gradio page for text completion (pilot, base) and chat (SFT) with Mozaik models."""

from mozaik.demo.app import (
    MODELS,
    ModelRegistry,
    ModelSpec,
    build_demo,
    download_model,
    stop_label,
    stream_chat,
    stream_completion,
)

__all__ = [
    "MODELS",
    "ModelRegistry",
    "ModelSpec",
    "build_demo",
    "download_model",
    "stop_label",
    "stream_chat",
    "stream_completion",
]
