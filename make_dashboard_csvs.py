"""Write tidy CSVs for a dashboard tool into dashboard/."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

ROOT = Path(__file__).parent; D = ROOT / "dashboard"; D.mkdir(exist_ok=True)
classes = json.load(open(ROOT / "skyclass-dataset/classes.json", encoding="utf-8"))
man = pd.read_csv(ROOT / "cache/manifest.csv"); tr = (man.split == "train").values
y = man.label[tr].astype(int).values; b = np.load(ROOT / "cache/folds.npy") == 0

# backbone scores
typ = {"convnext": "CNN", "resnet": "CNN", "efficientnet": "CNN", "tf_efficientnet": "CNN", "vgg": "CNN", "tv_vgg16": "CNN",
       "vit_small_patch14_dinov2": "ViT", "tv_vit_b16": "ViT", "tv_swin_t": "Swin", "swin": "Swin"}
def t(m):
    for k, v in typ.items():
        if m.startswith(k): return v
    return "CNN"
fr = pd.read_csv(ROOT / "results_frozen.csv")
rows = [{"model": r.model, "type": t(r.model), "mode": "frozen", "classifier": r.classifier, "macro_f1": r.grouped_cv_macro_f1,
         "evaluation": "grouped 5-fold CV"} for r in fr.itertuples()]
mf1 = lambda o: precision_recall_fscore_support(y[b], o.argmax(1), labels=range(7), average="macro", zero_division=0)[2]
for name, f, ty in [("convnext_tiny", "oof_ft_convnext_tiny_384_e15.npy", "CNN"), ("swin_tiny", "oof_ft_swin_tiny_patch4_window7_224_448_e15.npy", "Swin"),
                    ("efficientnet_b0", "oof_ft_efficientnet_b0_384_e12.npy", "CNN"), ("resnet50", "oof_ft_resnet50_384_e10.npy", "CNN")]:
    p = ROOT / f
    if p.exists() and np.load(p)[b].sum() > 0:
        rows.append({"model": name, "type": ty, "mode": "fine-tuned", "classifier": "end-to-end", "macro_f1": round(mf1(np.load(p)[b]), 4),
                     "evaluation": "grouped holdout fold 0"})
pd.DataFrame(rows).to_csv(D / "backbone_scores.csv", index=False)

# classifier scores
pd.DataFrame([{"features": r.model, "classifier": r.classifier, "macro_f1": r.grouped_cv_macro_f1} for r in fr.itertuples()]).to_csv(
    D / "classifier_scores.csv", index=False)

# version history
vh = [("v1", "frozen ConvNeXt-S + LogReg", 0.9025, None), ("v2", "frozen ConvNeXt-S + DINOv2-S + LogReg", 0.9031, 94.60),
      ("v3", "0.7 fine-tuned ConvNeXt-T (fold0) + 0.3 LogReg", 0.9554, 96.40), ("v4 / c01", "v3 recipe, ConvNeXt-T on full data", 0.9554, 96.40),
      ("v5 / c05", "v4 + pseudo-label ConvNeXt-T", 0.9554, 96.82), ("v6 / c08", "0.35 ConvNeXt-T + 0.35 Swin-T + 0.3 LogReg", 0.9618, 96.82),
      ("v7 / c06", "v6 with 3 ConvNeXt + 2 Swin models", 0.9600, 96.82), ("c02", "Swin-T fine-tuned only", 0.9377, 95.74),
      ("c03", "ConvNeXt-T fine-tuned only", 0.9352, 95.74), ("c04", "0.5 ConvNeXt + 0.5 Swin", 0.9523, 96.82),
      ("c07", "0.2 ConvNeXt + 0.4 Swin + 0.4 LogReg", 0.9608, 96.82), ("c09", "0.3 ConvNeXt + 0.5 Swin + 0.2 LogReg", 0.9593, 96.82),
      ("c10", "0.4 ConvNeXt + 0.4 Swin + 0.2 LogReg", 0.9570, 96.82), ("c11", "0.45 ConvNeXt + 0.4 Swin + 0.15 LogReg", 0.9593, None),
      ("c12", "0.1 ConvNeXt + 0.45 Swin + 0.45 LogReg", 0.9579, None), ("c13", "best remaining blend (see list.txt)", None, None)]
pd.DataFrame(vh, columns=["version", "description", "heldout_f1", "leaderboard_f1"]).to_csv(D / "version_history.csv", index=False)

# per-class + confusion for best holdout blend (v6 recipe)
o = 0.35 * np.load(ROOT / "oof_ft_convnext_tiny_384_e15.npy")[b] + 0.35 * np.load(ROOT / "oof_ft_swin_tiny_patch4_window7_224_448_e15.npy")[b] + 0.3 * np.load(ROOT / "oof_linear.npy")[b]
pr, rc, f1, sup = precision_recall_fscore_support(y[b], o.argmax(1), labels=range(7), zero_division=0)
pd.DataFrame({"class_id": range(7), "class_name": classes, "precision": pr.round(4), "recall": rc.round(4), "f1": f1.round(4), "support": sup}).to_csv(
    D / "per_class_f1.csv", index=False)
cm = confusion_matrix(y[b], o.argmax(1), labels=range(7))
pd.DataFrame([{"true_class": classes[i], "predicted_class": classes[j], "count": int(cm[i, j])} for i in range(7) for j in range(7)]).to_csv(
    D / "confusion_matrix.csv", index=False)

# class distribution
sub = pd.read_csv(ROOT / "submission.csv")
tc = np.bincount(y, minlength=7); pc = np.bincount(sub.prediction, minlength=7)
pd.DataFrame({"class_id": range(7), "class_name": classes, "train_count": tc, "train_share": (tc / tc.sum()).round(4),
              "predicted_count_val_test": pc, "predicted_share_val_test": (pc / pc.sum()).round(4)}).to_csv(D / "class_distribution.csv", index=False)
print(sorted(p.name for p in D.iterdir()))
