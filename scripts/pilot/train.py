"""Pilot (Mozaik-20M) training with configs/pilot.toml; --lr-sweep for a learning-rate sweep."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli.train import main  # noqa: E402

if __name__ == "__main__":
    main("pilot")
