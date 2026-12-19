"""Train on the prepared dataset and evaluate the validation-selected model."""

from train import run
from pathlib import Path
import sys

if __name__ == "__main__":
    dest = sys.argv[1] if len(sys.argv) > 1 else "replay01"
    if Path(dest).exists():
        raise SystemExit("Choose a new output directory, e.g. python p3.py replay02")
    sys.argv = [sys.argv[0], dest]
    run()
