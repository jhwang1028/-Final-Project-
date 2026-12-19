"""Re-run all held-out videos with the validation-selected model."""

from train import features, rows, labels, num_classes
import csv, numpy as np, torch
from torch import nn
from pathlib import Path


def load_model(folder="results"):
    import json
    from train import build
    folder = Path(folder)
    choice = json.loads((folder / "metrics.json").read_text())["selected"]
    state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    m = build(state["1.weight"].shape[1])
    m.load_state_dict(state)
    m.choice = choice
    return m.eval()


@torch.no_grad()
def predictions():
    m = load_model()
    for r in rows:
        if r["split"] != "test":
            continue
        x = features(r)[0][m.choice]
        p = m(torch.tensor(x[None], dtype=torch.float32)).softmax(1)[0].numpy()
        yield r, p


if __name__ == "__main__":
    with open(
        "results/test_predictions.csv", "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            ["clip", "source", "start", "end", "true", "predicted", "correct", *labels]
        )
        for r, p in predictions():
            pred = labels[p.argmax()]
            w.writerow(
                [
                    r["id"],
                    r["source"],
                    r["start"],
                    r["end"],
                    r["label"],
                    pred,
                    pred == r["label"],
                    *p,
                ]
            )
            print(r["id"], r["label"], pred, p)
