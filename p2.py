"""Combine the per-clip feature matrices in clips.csv order."""

import numpy as np
from train import rows
from pathlib import Path
from collections import Counter
from hashlib import sha256
from contextlib import ExitStack


def main():
    Path("dataset").mkdir(exist_ok=True)
    with ExitStack() as stack:
        clips = [
            stack.enter_context(np.load("processed/" + r["id"] + ".npz")) for r in rows
        ]
        arrays = {
            k: np.stack([c[k] for c in clips])
            for k in ["quality", "x0", "x1", "x2", "x3", "x4"]
        }
    np.savez_compressed(
        "dataset/motion.npz",
        manifest=sha256(Path("clips.csv").read_bytes()).hexdigest(),
        **arrays,
    )
    print(dict(Counter(r["split"] for r in rows)))


if __name__ == "__main__":
    main()
