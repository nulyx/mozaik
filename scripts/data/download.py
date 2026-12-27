"""Step 1: stream pilot, full or SFT sources from the Hugging Face Hub into raw files."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli.data import download_main  # noqa: E402

if __name__ == "__main__":
    download_main()
