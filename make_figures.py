"""Create the figures used in the README (docs/images/).
Needs the dataset in skyclass-dataset/, cache/ from prep_cache.py + make_groups.py,
the fine-tuning logs (ft_*.log) and the final hidden-set probabilities (hidden_proba_v7.npy).
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).parent
DATA = ROOT / "skyclass-dataset"
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Clear sky", "Cumulonimbus /\nNimbostratus", "Cumulus", "Stratocumulus /\nAltostratus",
           "Stratus", "Cirrostratus /\nCirrus", "Altocumulus /\nCirrocumulus"]
SHORT = ["Clear", "Cb/Ns", "Cu", "Sc/As", "St", "Ci/Cs", "Ac/Cc"]
ACCENT, GREY = "#2b6cb0", "#a0aec0"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.dpi": 110, "savefig.facecolor": "white"})

man = pd.read_csv(DATA / "manifest.csv")
train = man[man.split == "train"].reset_index(drop=True)
rng = np.random.default_rng(7)


def load(image_id, size=256, black=True):
    im = Image.open(DATA / "images" / f"{image_id}.png").convert("RGBA")
    bg = Image.new("RGBA", im.size, (0, 0, 0, 255) if black else (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, im).convert("RGB").resize((size, size), Image.BICUBIC))


def off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# 1. Example images per class
n = 3
fig, axes = plt.subplots(n, 7, figsize=(14, 6.4))
for c in range(7):
    ids = train[train.label == c].image_id.to_numpy()
    for r, iid in enumerate(rng.choice(ids, n, replace=False)):
        axes[r, c].imshow(load(iid, 200)); off(axes[r, c])
    axes[0, c].set_title(f"{c}: {CLASSES[c]}", fontsize=10)
fig.suptitle("Training examples per class (fisheye all-sky camera)", fontsize=13)
fig.savefig(OUT / "class_examples.png"); plt.close(fig)

# 2. Preprocessing and test-time augmentation
iid = train[train.label == 2].image_id.iloc[5]
raw = Image.open(DATA / "images" / f"{iid}.png")
fig = plt.figure(figsize=(14, 6))
gs = fig.add_gridspec(2, 7, height_ratios=[1.25, 1])
for i, (img, title) in enumerate([(load(iid, 769, black=False), f"1. Raw RGBA {raw.size[0]}x{raw.size[1]}\n(transparent outside the sky)"),
                                  (load(iid, 769), "2. Composite onto black"),
                                  (load(iid, 448), "3. Resize to 448x448,\ncache as one NumPy array")]):
    ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2]); ax.imshow(img); ax.set_title(title); off(ax)
base = load(iid, 160)
views = [np.rot90(base, k) for k in range(4)] + [np.rot90(base[:, ::-1], k) for k in range(4)]
names = ["0°", "90°", "180°", "270°", "flip", "flip+90°", "flip+180°", "flip+270°"]
sub = gs[1, :].subgridspec(1, 8)
for i, (v, nm) in enumerate(zip(views, names)):
    ax = fig.add_subplot(sub[0, i]); ax.imshow(v); ax.set_title(nm, fontsize=9); off(ax)
fig.text(0.5, 0.02, "4. Test-time augmentation: every prediction is the average over these 8 views "
         "(a sky image has no 'up')", ha="center", fontsize=11)
fig.savefig(OUT / "preprocessing.png"); plt.close(fig)

# 3. Near-duplicate groups (why grouped cross-validation)
groups = np.load(ROOT / "cache" / "groups.npy")
cache_man = pd.read_csv(ROOT / "cache" / "manifest.csv")
tr_ids = cache_man[cache_man.split == "train"].image_id.to_numpy()
sizes = np.bincount(groups)
big = [g for g in np.argsort(-sizes) if sizes[g] >= 5][:3]
fig, axes = plt.subplots(3, 5, figsize=(11, 7))
for r, g in enumerate(big):
    members = tr_ids[groups == g]
    for c, mid in enumerate(rng.choice(members, 5, replace=False)):
        axes[r, c].imshow(load(mid, 160)); off(axes[r, c])
    axes[r, 0].set_ylabel(f"group {r + 1}\n({sizes[g]} frames)", rotation=0, labelpad=40, va="center")
fig.suptitle("Near-duplicate frames from the same session are clustered into 457 groups.\n"
             "A whole group always stays on one side of the train/validation split, so the score is not inflated.",
             fontsize=11)
fig.savefig(OUT / "grouped_cv.png"); plt.close(fig)


# 4. Training curves (fold-0 holdout)
def parse(log):
    ep, loss, f1 = [], [], []
    for line in (ROOT / log).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"fold 0 ep (\d+)/\d+ loss ([\d.]+).*?(?:val macro-F1 ([\d.]+))?$", line.strip())
        if m:
            ep.append(int(m[1])); loss.append(float(m[2])); f1.append(float(m[3]) if m[3] else np.nan)
    return np.array(ep), np.array(loss), np.array(f1)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
for log, name, col in [("ft_fold0.log", "ConvNeXt-Tiny @384", ACCENT), ("ft_swin_fold0.log", "Swin-Tiny @448", "#dd6b20")]:
    ep, loss, f1 = parse(log)
    a1.plot(ep, loss, color=col, label=name)
    k = ~np.isnan(f1); a2.plot(ep[k], f1[k], "o-", color=col, label=name)
a1.set(title="Training loss", xlabel="epoch", ylabel="loss (label-smoothed CE)")
a2.axhline(0.9154, color=GREY, ls="--", label="frozen features + LogReg")
a2.set(title="Macro-F1 on held-out groups (fold 0)", xlabel="epoch", ylabel="macro-F1")
a1.legend(frameon=False); a2.legend(frameon=False, loc="lower right")
fig.savefig(OUT / "training_curves.png"); plt.close(fig)

# 5. Model comparison
rows = [("VGG16 (frozen)", 0.8389), ("ViT-B/16 (frozen)", 0.8831), ("EfficientNet-B0 (frozen)", 0.8861),
        ("DINOv2 ViT-S (frozen)", 0.8898), ("ResNet50 (frozen)", 0.8945), ("Swin-T (frozen)", 0.8953),
        ("ConvNeXt-S (frozen)", 0.9025), ("ConvNeXt-T fine-tuned", 0.9352), ("Swin-T fine-tuned", 0.9377),
        ("ConvNeXt-T + LogReg", 0.9554), ("ConvNeXt-T + Swin-T + LogReg", 0.9618)]
fig, ax = plt.subplots(figsize=(9, 5))
cols = [GREY] * 7 + ["#63b3ed"] * 2 + [ACCENT] * 2
ax.barh([r[0] for r in rows], [r[1] for r in rows], color=cols)
for i, (_, v) in enumerate(rows):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlim(0.8, 0.98); ax.set_xlabel("macro-F1 on held-out groups")
ax.set_title("Frozen backbones + logistic regression  ->  fine-tuning  ->  ensemble")
fig.savefig(OUT / "model_comparison.png"); plt.close(fig)

# 6. Confusion matrix and per-class F1 (fold-0 holdout of the final ensemble)
cm = pd.read_csv(ROOT / "dashboard" / "confusion_matrix.csv").pivot_table(
    index="true_class", columns="predicted_class", values="count", sort=False).to_numpy()
pc = pd.read_csv(ROOT / "dashboard" / "per_class_f1.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.1, 1]})
a1.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        if cm[i, j]:
            a1.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if i == j else "black")
a1.set_xticks(range(7), SHORT); a1.set_yticks(range(7), SHORT)
a1.set(xlabel="predicted", ylabel="true", title="Confusion matrix (held-out fold, 255 images)")
a2.barh(SHORT[::-1], pc.f1[::-1], color=ACCENT)
for i, v in enumerate(pc.f1[::-1]):
    a2.text(v - 0.01, i, f"{v:.2f}", va="center", ha="right", color="white", fontsize=9)
a2.set_xlim(0.7, 1.0); a2.set(title="F1 per class", xlabel="F1")
fig.savefig(OUT / "confusion_matrix.png"); plt.close(fig)

# 7. Example predictions on unlabelled validation/test images
hid = cache_man[cache_man.split != "train"].reset_index(drop=True)
proba = np.load(ROOT / "hidden_proba_v7.npy")
pred, conf = proba.argmax(1), proba.max(1)
pick = [rng.choice(np.where(pred == c)[0]) for c in range(7)]
pick += list(rng.choice(np.argsort(conf)[:25], 3, replace=False))  # a few uncertain ones
fig, axes = plt.subplots(2, 5, figsize=(13, 6.2))
for ax, i in zip(axes.ravel(), pick):
    ax.imshow(load(hid.image_id[i], 200)); off(ax)
    top2 = np.argsort(-proba[i])[:2]
    ax.set_title(f"{SHORT[top2[0]]} {proba[i, top2[0]]:.0%}  |  {SHORT[top2[1]]} {proba[i, top2[1]]:.0%}",
                 fontsize=9, color="black" if conf[i] > 0.6 else "#c05621")
fig.suptitle("Final ensemble on unseen images: top-2 classes with probability (orange = uncertain)", fontsize=12)
fig.savefig(OUT / "predictions.png"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
