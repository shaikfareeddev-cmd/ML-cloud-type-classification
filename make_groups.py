"""Approximate the hidden 'observation day' groups by clustering near-duplicate frames.
Agglomerative clustering (average linkage, cosine distance) on L2-normalised ConvNeXt + DINOv2 features of TRAIN images.
Then build 5 StratifiedGroupKFold folds -> cache/folds.npy (fold id per train image, train order).
train_linear.py and finetune.py both use these folds, so CV scores are comparable and less inflated.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).parent
TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
man = pd.read_csv(ROOT / "cache" / "manifest.csv")
tr = (man.split == "train").to_numpy()
y = man.loc[tr, "label"].astype(int).to_numpy()
fs = [p for p in ["convnext_small.fb_in22k_ft_in1k_384", "vit_small_patch14_dinov2.lvd142m"] if (ROOT / "feats" / f"{p}.npy").exists()]
X = np.concatenate([(lambda f: f / np.linalg.norm(f, axis=1, keepdims=True))(np.load(ROOT / "feats" / f"{p}.npy")[tr]) for p in fs], 1)
X /= np.linalg.norm(X, axis=1, keepdims=True)
for th in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
    g = AgglomerativeClustering(n_clusters=None, distance_threshold=th, metric="cosine", linkage="average").fit_predict(X)
    sizes = np.bincount(g)
    print(f"threshold {th}: {g.max()+1} groups, largest {sizes.max()}, singletons {(sizes==1).sum()}")
g = AgglomerativeClustering(n_clusters=None, distance_threshold=TH, metric="cosine", linkage="average").fit_predict(X)
folds = np.zeros(len(y), int)
for k, (_, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g)):
    folds[b] = k
np.save(ROOT / "cache" / "groups.npy", g)
np.save(ROOT / "cache" / "folds.npy", folds)
print(f"used threshold {TH}: {g.max()+1} groups; fold sizes {np.bincount(folds)}")
print("class counts per fold:\n", pd.crosstab(folds, y))
