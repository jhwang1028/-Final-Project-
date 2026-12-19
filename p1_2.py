"""Validate pose sequences and generate per-clip, interpolated feature matrices."""

from train import features, rows
from pathlib import Path
import numpy as np
import csv


def main():
    root = Path("processed")
    root.mkdir(exist_ok=True)
    with open("poses/sources.csv", encoding="utf-8-sig") as f:
        sources = list(csv.DictReader(f))
    assert len({s["sha256"] for s in sources}) == len(sources)
    for r in rows:
        assert r["split"] == {"P":"train","N":"train","A":"train","R":"train","B":"train","K":"test","M":"test","L":"test"}[r["source"]]
    for label in ("arms", "split", "jump"):
        ids = {r["source"] for r in rows if r["label"] == label}
        assert len(ids) >= 5, (label, ids)
        print(label, sorted(ids))
    assert set(s["id"] for s in sources) == {r["source"] for r in rows}
    for s in sources:
        key = s["id"]
        assert len({r["split"] for r in rows if r["source"] == key}) == 1
        with np.load(f"poses/{key}.npz") as z:
            assert z["d"].shape == (int(s["observations"]), 33, 7)
            assert (np.diff(z["t"]) > 0).all()
    for r in rows:
        x, q = features(r)
        assert all(np.isfinite(a).all() for a in x), r["id"]
        np.savez_compressed(
            root / (r["id"] + ".npz"),
            quality=q,
            **{f"x{i}": a for i, a in enumerate(x)},
        )
    print(len(sources), "sources,", len(rows), "clips processed")


if __name__ == "__main__":
    main()
