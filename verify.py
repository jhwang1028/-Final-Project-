"""Recompute held-out predictions and compare them with the saved results, without video."""

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train import features, labels, rows, num_classes


def verify():
    reference = json.loads(Path("results/metrics.json").read_text())
    test = [r for r in rows if r["split"] == "test"]
    assert [r["id"] for r in test] == ["K1", "K2", "K3", "M1", "M2", "L1", "L2"]
    assert not {r["source"] for r in test} & {
        r["source"] for r in rows if r["split"] != "test"
    }
    from evaluate import load_model
    model = load_model()
    with torch.no_grad():
        x = np.stack([features(r)[0][model.choice] for r in test])
        scores = model(torch.tensor(x, dtype=torch.float32)).softmax(1).numpy()
    np.testing.assert_allclose(scores, reference["test"], atol=1e-5, rtol=1e-5)
    correct = 0
    for r, s in zip(test, scores):
        pred = labels[s.argmax()]
        correct += int(pred == r["label"])
        print(f"{r['id']}  true={r['label']}  predicted={pred}  score={s.max():.1%}")
    print(f"PASS: {correct}/{len(test)} correct. Saved scores reproduced.")


if __name__ == "__main__":
    verify()
