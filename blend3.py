"""3-way blend on grouped fold 0: fine-tuned ConvNeXt-T + fine-tuned Swin-T + frozen LogReg.
Grid over weights; compares to the v3/v5 recipe (0.7 ConvNeXt + 0.3 LogReg) on the same 255 held-out images.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).parent
man = pd.read_csv(ROOT / "cache" / "manifest.csv")
y = man.loc[man.split == "train", "label"].astype(int).to_numpy()
b = np.load(ROOT / "cache" / "folds.npy") == 0
mf1 = lambda p: f1_score(y[b], p.argmax(1), labels=range(7), average="macro", zero_division=0)
C = np.load(ROOT / "oof_ft_convnext_tiny_384_e15.npy")[b]
S = np.load(ROOT / "oof_ft_swin_tiny_patch4_window7_224_448_e15.npy")[b]
L = np.load(ROOT / "oof_linear.npy")[b]
print(f"ConvNeXt-T alone {mf1(C):.4f} | Swin-T alone {mf1(S):.4f} | LogReg alone {mf1(L):.4f}")
print(f"v5 recipe 0.7C+0.3L: {mf1(0.7*C+0.3*L):.4f}")
res = []
for wc in np.arange(0, 1.01, 0.1):
    for ws in np.arange(0, 1.01 - wc, 0.1):
        wl = 1 - wc - ws
        res.append((mf1(wc * C + ws * S + wl * L), round(wc, 1), round(ws, 1), round(wl, 1)))
res.sort(reverse=True)
for r in res[:8]:
    print(f"F1 {r[0]:.4f}  convnext {r[1]}  swin {r[2]}  logreg {r[3]}")
# a robust middle choice, not just the argmax
for wc, ws, wl in [(0.35, 0.35, 0.3), (0.4, 0.3, 0.3), (0.3, 0.4, 0.3), (0.5, 0.3, 0.2)]:
    print(f"fixed {wc}/{ws}/{wl}: {mf1(wc*C+ws*S+wl*L):.4f}")
