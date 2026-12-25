"""Make README assets from downloaded Kaggle run outputs in results/raw/."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RAW = Path("results/raw"); OUT = Path("assets"); OUT.mkdir(exist_ok=True)

def load_history(name):
    p = RAW / name
    return json.loads(p.read_text()) if p.exists() else None

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, label in [("baseline_history.json", "Vanilla U-Net"), ("attention_history.json", "Attention U-Net")]:
    h = load_history(name)
    if not h: continue
    rows = h if isinstance(h, list) else h.get("history", [])
    ep = [r["epoch"] for r in rows]
    axes[0].plot(ep, [r["val_dice"] for r in rows], label=label)
    axes[1].plot(ep, [r["train_loss"] for r in rows], label=label)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Validation Dice"); axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Train loss"); axes[1].legend(); axes[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "training_curves.png", dpi=200); plt.close(fig)

csv = RAW / "attention_test_per_slice.csv"
if csv.exists():
    df = pd.read_csv(csv)
    tumour = df[df.get("truth_pixels", 0) > 0].copy() if "truth_pixels" in df else df
    worst = tumour.nsmallest(10, "dice") if "dice" in tumour else tumour.head(10)
    worst.to_csv("results/failure_cases.csv", index=False)
    print("failure_cases", len(worst))
print("assets done", list(OUT.iterdir()))
