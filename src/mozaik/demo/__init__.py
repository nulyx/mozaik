"""Demo: a Gradio page for text completion (pilot, base) and chat (SFT) with Mozaik models."""

from mozaik.demo.app import (
    CHECKPOINT_CANDIDATES,
    MODELS,
    ModelRegistry,
    ModelSpec,
    build_demo,
    discover_checkpoints,
    download_model,
    stop_label,
    stream_chat,
    stream_completion,
)

__all__ = [
    "CHECKPOINT_CANDIDATES",
    "MODELS",
    "ModelRegistry",
    "ModelSpec",
    "build_demo",
    "discover_checkpoints",
    "download_model",
    "stop_label",
    "stream_chat",
    "stream_completion",
]
