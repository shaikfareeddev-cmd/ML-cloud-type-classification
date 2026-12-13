"""Score every frozen-feature backbone with LogisticRegression and LightGBM on the SAME grouped 5-fold CV.
Writes results_frozen.csv (model, classifier, grouped-CV macro-F1) for model_comparison.md.
Usage: python eval_frozen.py [model names...]   (default: all in feats/)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
import lightgbm as lgb

ROOT = Path(__file__).parent
man = pd.read_csv(ROOT / "cache" / "manifest.csv")
tr = (man.split == "train").to_numpy()
y = man.loc[tr, "label"].astype(int).to_numpy()
folds = np.load(ROOT / "cache" / "folds.npy")
SPLITS = [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(5)]
mf1 = lambda a, b: f1_score(a, b, labels=range(7), average="macro", zero_division=0)
names = sys.argv[1:] or sorted(p.stem for p in (ROOT / "feats").glob("*.npy"))
out = ROOT / "results_frozen.csv"
rows = pd.read_csv(out).to_dict("records") if out.exists() else []
done = {(r["model"], r["classifier"]) for r in rows}


def cv(make, X):
    P = np.zeros((len(y), 7))
    for a, b in SPLITS:
        P[b] = make().fit(X[a], y[a]).predict_proba(X[b])
    return mf1(y, P.argmax(1))


for n in names:
    X = np.load(ROOT / "feats" / f"{n}.npy")[tr]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    if (n, "LogReg") not in done:
        s = max(cv(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)), X)
                for C in (0.01, 0.03, 0.1, 0.3))
        rows.append({"model": n, "classifier": "LogReg", "grouped_cv_macro_f1": round(s, 4)})
        print(n, "LogReg", round(s, 4), flush=True)
    if (n, "LightGBM (PCA128)") not in done:
        mk = lambda: make_pipeline(StandardScaler(), PCA(128, random_state=0), lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, class_weight="balanced", min_child_samples=10, verbose=-1, random_state=0))
        s = cv(mk, X)
        rows.append({"model": n, "classifier": "LightGBM (PCA128)", "grouped_cv_macro_f1": round(s, 4)})
        print(n, "LightGBM", round(s, 4), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
