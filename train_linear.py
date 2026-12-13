"""Stage A, step 2: logistic regression on frozen features, 5-fold stratified CV on train.
Evaluates each backbone alone and the concatenation of the best ones, picks the best by
out-of-fold macro-F1, refits on all train and writes submission.csv (validation + test rows).
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path(__file__).parent
man = pd.read_csv(ROOT / "cache" / "manifest.csv")
tr = (man.split == "train").to_numpy()
hid = ~tr
y = man.loc[tr, "label"].astype(int).to_numpy()
names = sorted(p.stem for p in (ROOT / "feats").glob("*.npy"))
F = {n: np.load(ROOT / "feats" / f"{n}.npy") for n in names}
FOLDS_FILE = ROOT / "cache" / "folds.npy"
if FOLDS_FILE.exists():  # grouped folds (near-duplicate clusters) from make_groups.py
    _f = np.load(FOLDS_FILE)
    SPLITS = [(np.where(_f != k)[0], np.where(_f == k)[0]) for k in range(5)]
    CV_NAME = "grouped 5-fold"
else:
    SPLITS = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y))
    CV_NAME = "random 5-fold"
mf1 = lambda a, b: f1_score(a, b, labels=range(7), average="macro", zero_division=0)


def l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def build(combo):
    return np.concatenate([l2(F[n]) for n in combo], axis=1)


def make(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def oof(X, C):
    P = np.zeros((tr.sum(), 7))
    Xt = X[tr]
    for a, b in SPLITS:
        P[b] = make(C).fit(Xt[a], y[a]).predict_proba(Xt[b])
    return P


results = []
log = []
Cs = [0.01, 0.03, 0.1, 0.3, 1.0]
for n in names:
    best = max(((mf1(y, oof(build([n]), C).argmax(1)), C) for C in Cs))
    results.append(((n,), best[1], best[0]))
    log.append(f"{n:50s} C={best[1]:<7} OOF macro-F1={best[0]:.4f}")
    print(log[-1], flush=True)

ranked = [r[0][0] for r in sorted(results, key=lambda r: -r[2])]
for k in (2, 3, 4):
    for combo in itertools.combinations(ranked[:min(len(ranked), 4)], k):
        best = max(((mf1(y, oof(build(combo), C).argmax(1)), C) for C in Cs))
        results.append((combo, best[1], best[0]))
        log.append(f"{'+'.join(c.split('.')[0] for c in combo):50s} C={best[1]:<7} OOF macro-F1={best[0]:.4f}")
        print(log[-1], flush=True)

combo, C, score = max(results, key=lambda r: r[2])
X = build(combo)
P = oof(X, C)
np.save(ROOT / "oof_linear.npy", P)
pred = P.argmax(1)
per = f1_score(y, pred, labels=range(7), average=None, zero_division=0)
cm = confusion_matrix(y, pred, labels=range(7))
summary = [f"\n[{CV_NAME}] BEST linear: {combo} C={C} OOF macro-F1={score:.4f}",
           "per-class F1: " + " ".join(f"{i}:{v:.3f}" for i, v in enumerate(per)),
           "confusion (rows=true):\n" + str(cm)]
print("\n".join(summary))
(ROOT / "results_linear.txt").write_text("\n".join(log + summary))

model = make(C).fit(X[tr], y)
Ph = model.predict_proba(X[hid])
np.save(ROOT / "hidden_proba_linear.npy", Ph)
sub = pd.DataFrame({"image_id": man.loc[hid, "image_id"].to_numpy(), "prediction": Ph.argmax(1).astype(int)})
sub.to_csv(ROOT / "submission_linear.csv", index=False)
import sys
tag = sys.argv[1] if len(sys.argv) > 1 else None
if tag:  # versioned copy + log line
    (ROOT / "submissions").mkdir(exist_ok=True)
    sub.to_csv(ROOT / "submissions" / f"{tag}.csv", index=False)
    with open(ROOT / "submissions" / "log.txt", "a") as fh:
        fh.write(f"{tag}.csv | frozen {'+'.join(combo)} LogReg C={C} | {CV_NAME} OOF macro-F1 {score:.4f} | per-class " + " ".join(f"{i}:{v:.3f}" for i, v in enumerate(per)) + "\n")
print("wrote submission_linear.csv (submission.csv NOT changed)", len(sub), "rows; prediction counts:", sub.prediction.value_counts().sort_index().to_dict())
