"""Chat fine-tuning (SFT) from the base model with configs/mozaik-150m-sft.toml."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli.train import main  # noqa: E402

if __name__ == "__main__":
    main("sft")
