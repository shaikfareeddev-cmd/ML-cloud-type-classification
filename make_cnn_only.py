"""CNN-only candidate (no Swin, no ViT/DINOv2): fine-tuned ConvNeXt-T (+ fine-tuned EffNet-B0 / ResNet50 if available)
+ LogReg on frozen CNN features (ConvNeXt-S [+ ResNet50, EffNet-B0]). Weights chosen on grouped fold 0."""
import os, glob, itertools
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

man = pd.read_csv("cache/manifest.csv"); tr = (man.split == "train").values; ids = man.image_id[~tr].values
y = man.label[tr].astype(int).values; folds = np.load("cache/folds.npy"); b = folds == 0
mf1 = lambda yt, p: f1_score(yt, p.argmax(1), labels=range(7), average="macro", zero_division=0)
l2 = lambda f: f / np.linalg.norm(f, axis=1, keepdims=True)
ld = np.load

# LogReg on CNN features: pick feature set on fold 0
best_lr = None
for combo in [["convnext_small.fb_in22k_ft_in1k_384"], ["convnext_small.fb_in22k_ft_in1k_384", "resnet50.a1_in1k"],
              ["convnext_small.fb_in22k_ft_in1k_384", "resnet50.a1_in1k", "efficientnet_b0.ra_in1k"]]:
    X = np.concatenate([l2(ld(f"feats/{n}.npy")) for n in combo], 1)
    Xt = X[tr]
    for C in (0.03, 0.1, 0.3):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(Xt[~b], y[~b])
        s = mf1(y[b], m.predict_proba(Xt[b]))
        if best_lr is None or s > best_lr[0]:
            best_lr = (s, combo, C, m.predict_proba(Xt[b]), X)
s, combo, C, oL, X = best_lr
print(f"CNN LogReg {'+'.join(c.split('.')[0] for c in combo)} C={C}: fold-0 {s:.4f}")
L = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[tr], y).predict_proba(X[~tr])

members = {"convnext_t": (ld("oof_ft_convnext_tiny_384_e15.npy")[b],
                          np.mean([ld("hidden_proba_ft_convnext_tiny_384_e15.npy"), ld("hidden_proba_ft_convnext_tiny_384_e15_full_s0.npy"),
                                   ld("hidden_proba_ft_convnext_tiny_384_e15_pl_full_s1.npy")], 0))}
for tag, f in [("effnet_b0", "efficientnet_b0_384_e12"), ("resnet50", "resnet50_384_e10")]:
    if os.path.exists(f"oof_ft_{f}.npy") and os.path.exists(f"hidden_proba_ft_{f}.npy"):
        o = ld(f"oof_ft_{f}.npy")[b]
        if o.sum() > 0:
            members[tag] = (o, ld(f"hidden_proba_ft_{f}.npy")); print(f"fine-tuned {tag} fold-0 {mf1(y[b], o):.4f}")
names = list(members)
grid = [w for w in itertools.product(*[np.arange(0, 1.01, 0.1)] * len(names)) if 0.5 <= sum(w) <= 0.95]
res = []
for w in grid:
    wl = 1 - sum(w)
    p = sum(wi * members[n][0] for wi, n in zip(w, names)) + wl * oL
    res.append((mf1(y[b], p), w, wl))
res.sort(key=lambda r: -r[0])
sc, w, wl = res[0]
print("best CNN-only blend:", dict(zip(names, np.round(w, 2))), "logreg", round(wl, 2), f"fold-0 {sc:.4f}")
H = sum(wi * members[n][1] for wi, n in zip(w, names)) + wl * L
p = H.argmax(1)
v6 = pd.read_csv("submissions/v6_convnext+swin_fold0+lr.csv").prediction.values
c05 = pd.read_csv("submissions/v5_ft_pseudolabel_ens.csv").prediction.values
dup = any((p == pd.read_csv(f).prediction.values).all() for f in glob.glob("final_candidates/c*.csv"))
print(f"differs from v6: {(p != v6).sum()}, from v5/c05: {(p != c05).sum()}, duplicate: {dup}")
recipe = " + ".join(f"{wi:.1f} {n} fine-tuned" for wi, n in zip(w, names) if wi > 0) + f" + {wl:.1f} LogReg({'+'.join(c.split('.')[0] for c in combo)})"
pd.DataFrame({"image_id": ids, "prediction": p}).to_csv("final_candidates/c13_cnn_only.csv", index=False)
open("final_candidates/c13_cnn_only.txt", "w", encoding="utf-8").write(
    f"c13_cnn_only.csv | CNN only: {recipe} | fold-0 holdout {sc:.4f} | differs from v6 in {(p != v6).sum()}, from c05 in {(p != c05).sum()} | duplicate of existing: {dup}\n")
print("SAVED final_candidates/c13_cnn_only.csv |", recipe)
