"""c13_best: best fold-0 holdout blend over all available members, subject to: distinct from c04-c12, <= 6 diffs vs v6."""
import os, glob, itertools
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

man = pd.read_csv("cache/manifest.csv"); tr = (man.split == "train").values; ids = man.image_id[~tr].values
y = man.label[tr].astype(int).values; b = np.load("cache/folds.npy") == 0
mf1 = lambda p: f1_score(y[b], p.argmax(1), labels=range(7), average="macro", zero_division=0)
ld = np.load
M = {"convnext": (ld("oof_ft_convnext_tiny_384_e15.npy")[b], np.mean([ld("hidden_proba_ft_convnext_tiny_384_e15.npy"),
        ld("hidden_proba_ft_convnext_tiny_384_e15_full_s0.npy"), ld("hidden_proba_ft_convnext_tiny_384_e15_pl_full_s1.npy")], 0)),
     "swin": (ld("oof_ft_swin_tiny_patch4_window7_224_448_e15.npy")[b], np.mean([ld("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15.npy"),
        ld("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15_full_s0.npy")], 0)),
     "logreg": (ld("oof_linear.npy")[b], ld("hidden_proba_linear.npy"))}
for tag, f in [("effnet_b0", "efficientnet_b0_384_e12"), ("resnet50", "resnet50_384_e10")]:
    if os.path.exists(f"oof_ft_{f}.npy") and os.path.exists(f"hidden_proba_ft_{f}.npy") and ld(f"oof_ft_{f}.npy")[b].sum() > 0:
        M[tag] = (ld(f"oof_ft_{f}.npy")[b], ld(f"hidden_proba_ft_{f}.npy"))
for k, (o, _) in M.items():
    print(f"{k:10s} alone fold-0 {mf1(o):.4f}")
names = list(M)
v6 = pd.read_csv("submissions/v6_convnext+swin_fold0+lr.csv").prediction.values
ex = [pd.read_csv(f).prediction.values for f in glob.glob("final_candidates/c*.csv")]
steps = np.arange(0, 1.001, 0.05)
res = []
for w in itertools.product(steps, repeat=len(names) - 1):
    wl = 1 - sum(w)
    if wl < -1e-9:
        continue
    ws = list(w) + [wl]
    o = sum(wi * M[n][0] for wi, n in zip(ws, names))
    res.append((mf1(o), ws))
res.sort(key=lambda r: -r[0])
print("top holdout blends:")
for s, ws in res[:5]:
    print(f"  {s:.4f}", dict(zip(names, np.round(ws, 2))))
for s, ws in res:
    p = sum(wi * M[n][1] for wi, n in zip(ws, names)).argmax(1)
    d6 = (p != v6).sum()
    if d6 <= 6 and not any((p == q).all() for q in ex):
        recipe = " + ".join(f"{wi:.2f} {n}" for wi, n in zip(ws, names) if wi > 0)
        pd.DataFrame({"image_id": ids, "prediction": p}).to_csv("final_candidates/c13_best.csv", index=False)
        open("final_candidates/list.txt", "a", encoding="utf-8").write(
            f"c13_best.csv | {recipe} | fold-0 holdout {s:.4f} | differs from v6 in {d6} of 352  <- LAST upload, then stop\n")
        print(f"SAVED c13_best.csv: {recipe} | holdout {s:.4f} | diff v6 {d6}")
        break
