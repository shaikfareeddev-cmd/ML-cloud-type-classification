"""Blend fine-tuned probabilities with the frozen-feature LogReg (v2) probabilities.
Picks the blend weight on the grouped-CV folds that have fine-tune OOF predictions.
Usage: python blend.py <oof_ft.npy> <hidden_ft.npy> [tag]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).parent
man = pd.read_csv(ROOT / "cache" / "manifest.csv")
tr = (man.split == "train").to_numpy()
y = man.loc[tr, "label"].astype(int).to_numpy()
mf1 = lambda a, b: f1_score(a, b, labels=range(7), average="macro", zero_division=0)

Pl, Hl = np.load(ROOT / "oof_linear.npy"), np.load(ROOT / "hidden_proba_linear.npy")
Pf, Hf = np.load(ROOT / sys.argv[1]), np.load(ROOT / sys.argv[2])
have = Pf.sum(1) > 0  # rows with fine-tune OOF
print(f"rows with fine-tune OOF: {have.sum()}")
best = None
for w in np.linspace(0, 1, 11):
    s = mf1(y[have], (w * Pf[have] + (1 - w) * Pl[have]).argmax(1))
    print(f"w_ft={w:.1f} macro-F1={s:.4f}")
    if best is None or s > best[1]:
        best = (w, s)
w = best[0]
print("best weight", best)
per = f1_score(y[have], (w * Pf[have] + (1 - w) * Pl[have]).argmax(1), labels=range(7), average=None)
print("per-class:", np.round(per, 3))
if len(sys.argv) > 3:
    H = w * Hf + (1 - w) * Hl
    sub = pd.DataFrame({"image_id": man.loc[~tr, "image_id"].to_numpy(), "prediction": H.argmax(1).astype(int)})
    sub.to_csv(ROOT / "submissions" / f"{sys.argv[3]}.csv", index=False)
    np.save(ROOT / f"hidden_proba_{sys.argv[3]}.npy", H)
    with open(ROOT / "submissions" / "log.txt", "a") as fh:
        fh.write(f"{sys.argv[3]}.csv | blend w_ft={w:.1f} of {sys.argv[2]} + linear v2 | grouped-CV macro-F1 on {have.sum()} OOF rows {best[1]:.4f} | per-class " + " ".join(f"{i}:{v:.3f}" for i, v in enumerate(per)) + "\n")
    print("wrote", sys.argv[3], sub.prediction.value_counts().sort_index().to_dict())
