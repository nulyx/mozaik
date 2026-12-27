"""Chat model evaluation: SFT BPB, benchmarks, 50-question chat set, speed, reports/sft.md."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main("sft")
