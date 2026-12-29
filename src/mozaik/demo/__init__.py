"""Demo: a Gradio web page for text completion with a Mozaik base model."""

from mozaik.demo.app import (
    DEFAULT_FILE,
    DEFAULT_REPO,
    build_demo,
    download_model,
    stop_label,
    stream_completion,
)

__all__ = [
    "DEFAULT_FILE",
    "DEFAULT_REPO",
    "build_demo",
    "download_model",
    "stop_label",
    "stream_completion",
]
