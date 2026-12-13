"""Compare classic ML classifiers on the frozen features (same grouped 5-fold CV as everything else).
Linear SVM, RBF SVM, Random Forest, kNN; appends to results_frozen.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

ROOT = Path(__file__).parent
man = pd.read_csv(ROOT / "cache" / "manifest.csv")
tr = (man.split == "train").to_numpy()
y = man.loc[tr, "label"].astype(int).to_numpy()
folds = np.load(ROOT / "cache" / "folds.npy")
SPLITS = [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(5)]
mf1 = lambda a, b: f1_score(a, b, labels=range(7), average="macro", zero_division=0)
out = ROOT / "results_frozen.csv"
rows = pd.read_csv(out).to_dict("records")
done = {(r["model"], r["classifier"]) for r in rows}

CLFS = {
    "Linear SVM": [lambda C=C: make_pipeline(StandardScaler(), LinearSVC(C=C, class_weight="balanced", max_iter=5000)) for C in (0.0003, 0.001, 0.003)],
    "RBF SVM": [lambda C=C: make_pipeline(StandardScaler(), SVC(C=C, gamma="scale", class_weight="balanced")) for C in (1, 3, 10)],
    "Random Forest": [lambda: RandomForestClassifier(500, class_weight="balanced_subsample", n_jobs=6, random_state=0)],
    "kNN (k=7, cosine)": [lambda: KNeighborsClassifier(7, metric="cosine", weights="distance")],
}

for n in ["convnext_small.fb_in22k_ft_in1k_384", "vit_small_patch14_dinov2.lvd142m", "resnet50.a1_in1k", "efficientnet_b0.ra_in1k", "tv_swin_t"]:
    X = np.load(ROOT / "feats" / f"{n}.npy")[tr]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    for cname, makers in CLFS.items():
        if (n, cname) in done:
            continue
        best = 0
        for mk in makers:
            pred = np.zeros(len(y), int)
            for a, b in SPLITS:
                pred[b] = mk().fit(X[a], y[a]).predict(X[b])
            best = max(best, mf1(y, pred))
        rows.append({"model": n, "classifier": cname, "grouped_cv_macro_f1": round(best, 4)})
        print(n, cname, round(best, 4), flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
