"""c14: c13 blend + Swin-T seed2 + pseudo-labels (fold0). Save only if fold-0 holdout beats c13 (0.9641), distinct, <=6 diffs vs v6."""
import glob
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

man = pd.read_csv("cache/manifest.csv"); tr = (man.split == "train").values; ids = man.image_id[~tr].values
y = man.label[tr].astype(int).values; b = np.load("cache/folds.npy") == 0
mf1 = lambda o: f1_score(y[b], o.argmax(1), labels=range(7), average="macro", zero_division=0)
ld = np.load
W = dict(c=0.25, s=0.30, l=0.40, e=0.05)
o13 = (W["c"] * ld("oof_ft_convnext_tiny_384_e15.npy")[b] + W["s"] * ld("oof_ft_swin_tiny_patch4_window7_224_448_e15.npy")[b]
       + W["l"] * ld("oof_linear.npy")[b] + W["e"] * ld("oof_ft_efficientnet_b0_384_e12.npy")[b])
C = np.mean([ld("hidden_proba_ft_convnext_tiny_384_e15.npy"), ld("hidden_proba_ft_convnext_tiny_384_e15_full_s0.npy"),
             ld("hidden_proba_ft_convnext_tiny_384_e15_pl_full_s1.npy")], 0)
S = np.mean([ld("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15.npy"), ld("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15_full_s0.npy")], 0)
H13 = W["c"] * C + W["s"] * S + W["l"] * ld("hidden_proba_linear.npy") + W["e"] * ld("hidden_proba_ft_efficientnet_b0_384_e12.npy")
oX, HX = ld("oof_ft_swin_tiny_patch4_window7_224_448_e10_pl.npy")[b], ld("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e10_pl.npy")
base = mf1(o13)
print(f"Swin2-PL alone {mf1(oX):.4f} | c13 blend {base:.4f}")
v6 = pd.read_csv("submissions/v6_convnext+swin_fold0+lr.csv").prediction.values
ex = [pd.read_csv(f).prediction.values for f in glob.glob("final_candidates/c*.csv")]
res = sorted(((mf1((1 - w) * o13 + w * oX), w) for w in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)), reverse=True)
for s, w in res:
    print(f"  wSwin2={w}: {s:.4f}")
saved = False
for s, w in res:
    if s <= base:
        break
    p = ((1 - w) * H13 + w * HX).argmax(1)
    if (p != v6).sum() <= 6 and not any((p == q).all() for q in ex):
        pd.DataFrame({"image_id": ids, "prediction": p}).to_csv("final_candidates/c14_swin2_pl.csv", index=False)
        open("final_candidates/list.txt", "a", encoding="utf-8").write(
            f"c14_swin2_pl.csv | {1-w:.2f} x c13 blend + {w} Swin-T seed2 + pseudo-labels (fold0) | fold-0 holdout {s:.4f} | differs from v6 in {(p != v6).sum()}\n")
        print(f"SAVED c14 w={w} holdout {s:.4f} diff_v6 {(p != v6).sum()}"); saved = True
        break
if not saved:
    print("NO c14")
