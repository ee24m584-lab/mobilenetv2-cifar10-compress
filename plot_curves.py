"""Plot baseline loss/accuracy curves from the saved training history."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/mbv2_baseline_history.json"
h = json.load(open(path))
ep = [r["epoch"] + 1 for r in h]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(ep, [r["train_loss"] for r in h], label="train")
ax[0].plot(ep, [r["val_loss"] for r in h], label="test")
ax[0].set(xlabel="epoch", ylabel="loss", title="Loss")
ax[1].plot(ep, [r["train_acc"] for r in h], label="train (augmented)")
ax[1].plot(ep, [r["val_acc"] for r in h], label="test")
ax[1].set(xlabel="epoch", ylabel="top-1 acc (%)", title="Accuracy")
for a in ax:
    a.legend()
    a.grid(alpha=.3)
plt.tight_layout()
plt.savefig("baseline_curves.png", dpi=150)
print("saved baseline_curves.png")
