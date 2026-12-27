"""Download (streaming), clean and write pilot, full or SFT data: docs/kullanim/betikler.md."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli.data import main  # noqa: E402

if __name__ == "__main__":
    main()
