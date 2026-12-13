"""c13 options: (a) v7 blend with the pseudo-label Swin added to the Swin group; (b) + fine-tuned EfficientNet-B0 if it helps holdout.
Usage: python make_c13.py [a|b]"""
import sys, glob, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

man = pd.read_csv("cache/manifest.csv"); hid = man.split != "train"; ids = man.image_id[hid].values
y = man.loc[man.split == "train", "label"].astype(int).values; b = np.load("cache/folds.npy") == 0
mf1 = lambda p: f1_score(y[b], p.argmax(1), labels=range(7), average="macro", zero_division=0)
ld = np.load
C = np.mean([ld("hidden_proba_ft_convnext_tiny_384_e15.npy"), ld("hidden_proba_ft_convnext_tiny_384_e15_full_s0.npy"),
             ld("hidden_proba_ft_convnext_tiny_384_e15_pl_full_s1.npy")], 0)
sw = ["hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15.npy", "hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15_full_s0.npy"]
if os.path.exists("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15_pl_full_s1.npy"):
    sw.append("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15_pl_full_s1.npy")
S = np.mean([ld(f) for f in sw], 0)
L = ld("hidden_proba_linear.npy")
v6 = pd.read_csv("submissions/v6_convnext+swin_fold0+lr.csv").prediction.values
ex = [pd.read_csv(f).prediction.values for f in glob.glob("final_candidates/c*.csv")]
mode = sys.argv[1] if len(sys.argv) > 1 else "a"
if mode == "a":
    H = 0.35 * C + 0.35 * S + 0.3 * L
    recipe, h = f"0.35 ConvNeXt-T(fold0+full+PL) + 0.35 Swin-T({len(sw)} models incl. pseudo-label seed) + 0.3 LogReg", "n/a (PL model has no holdout)"
    name = "c13_v7_plus_swinPL.csv"
else:
    oC, oS, oL = ld("oof_ft_convnext_tiny_384_e15.npy")[b], ld("oof_ft_swin_tiny_patch4_window7_224_448_e15.npy")[b], ld("oof_linear.npy")[b]
    oE = ld("oof_ft_efficientnet_b0_384_e12.npy")[b]
    print(f"EffNet-B0 fine-tuned alone holdout {mf1(oE):.4f}; v6 recipe {mf1(0.35*oC+0.35*oS+0.3*oL):.4f}")
    best = max((mf1((1 - we) * (0.35 * oC + 0.35 * oS + 0.3 * oL) + we * oE), we) for we in (0.1, 0.15, 0.2, 0.25, 0.3))
    print("best with EffNet-B0:", best)
    if best[0] <= mf1(0.35 * oC + 0.35 * oS + 0.3 * oL):
        sys.exit("EffNet-B0 does not improve the holdout -> NOT SAVED")
    we = best[1]
    E = ld("hidden_proba_ft_efficientnet_b0_384_e12.npy")
    H = (1 - we) * (0.35 * C + 0.35 * S + 0.3 * L) + we * E
    recipe, h = f"{1-we:.2f} x v7-blend + {we} EfficientNet-B0 fine-tuned (fold0)", f"{best[0]:.4f}"
    name = "c13_v7_plus_effnetb0.csv"
p = H.argmax(1)
d6 = (p != v6).sum(); dup = any((p == q).all() for q in ex)
print(f"{name}: differs from v6 in {d6}; duplicate of existing candidate: {dup}; holdout {h}")
if d6 <= 6 and not dup:
    pd.DataFrame({"image_id": ids, "prediction": p}).to_csv("final_candidates/" + name, index=False)
    open("final_candidates/list.txt", "a", encoding="utf-8").write(f"{name} | {recipe} | holdout {h} | differs from v6 in {d6} of 352\n")
    print("SAVED", name)
else:
    print("NOT SAVED")
