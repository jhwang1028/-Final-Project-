from train import features, rows
import numpy as np
import csv
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a2b5c6",
        "text.color": "#123553",
        "ytick.color": "#355270",
        "xtick.color": "#355270",
    }
)
fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
for r, c in zip(
    [r for r in rows if r["label"]=="jump" and r["source"]!="L"],
    ["#657892", "#759cbb", "#7c72a1", "#05866c", "#ce4b21"],
):
    v = features(r)[0][4][:, 2] * 10
    ax.plot(
        np.linspace(0, 100, 30),
        v,
        label=r["id"],
        color=c,
        lw=3 if r["id"]=="K2" else 1.8,
    )
ax.legend(ncol=5, frameon=False, fontsize=12, loc="upper left")
ax.grid(axis="y", alpha=0.25)
ax.set(xlabel="Clip progress (%)", ylabel="Hip rise (% of frame height)", ylim=(-3, 27))
fig.savefig("jump.png", dpi=170)
fig, ax = plt.subplots(figsize=(7.8, 4.1), layout="constrained")
for k, c in [("train_loss", "#006baa"), ("val_loss", "#db6328")]:
    h = [
        float(r[k])
        for r in csv.DictReader(open("results/history.csv"))
        if r["model"] == "4"
    ]
    ax.plot(np.arange(1, 61), h, color=c, lw=3, label=k.split("_")[0].capitalize())
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.25)
ax.set(xlabel="Epoch", ylabel="Cross entropy")
fig.savefig("loss.png", dpi=170)
