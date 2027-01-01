"""Base (Mozaik-150M) pretraining with configs/mozaik-150m-base.toml; use torchrun on many GPUs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli.train import main  # noqa: E402

if __name__ == "__main__":
    main("base")
