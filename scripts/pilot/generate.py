"""Text completion with the pilot model; prompts are written by us."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli.generate import main  # noqa: E402

if __name__ == "__main__":
    main("pilot")
