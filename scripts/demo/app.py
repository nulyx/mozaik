"""Gradio demo page: text completion with a Mozaik base model in the browser."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli.demo import main  # noqa: E402

if __name__ == "__main__":
    main()
