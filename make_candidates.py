"""Build final_candidates/: up to 10 distinct strong CSVs (most trusted last) + list.txt.
Holdout = grouped fold 0 (255 imgs) using the fold-0 OOF probabilities of the same members."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).parent
OUT = ROOT / "final_candidates"; OUT.mkdir(exist_ok=True)
man = pd.read_csv(ROOT / "cache/manifest.csv"); hid = man.split != "train"; ids = man.image_id[hid].values
y = man.loc[man.split == "train", "label"].astype(int).to_numpy(); b = np.load(ROOT / "cache/folds.npy") == 0
mf1 = lambda p: f1_score(y[b], p.argmax(1), labels=range(7), average="macro", zero_division=0)
ld = lambda f: np.load(ROOT / f)
# holdout (fold-0 OOF) members
oC, oS, oL = ld("oof_ft_convnext_tiny_384_e15.npy")[b], ld("oof_ft_swin_tiny_patch4_window7_224_448_e15.npy")[b], ld("oof_linear.npy")[b]
# hidden-set members
C = np.mean([ld("hidden_proba_ft_convnext_tiny_384_e15.npy"), ld("hidden_proba_ft_convnext_tiny_384_e15_full_s0.npy"),
             ld("hidden_proba_ft_convnext_tiny_384_e15_pl_full_s1.npy")], 0)
S = np.mean([ld("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15.npy"),
             ld("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15_full_s0.npy")], 0)
L = ld("hidden_proba_linear.npy")
v6 = pd.read_csv(ROOT / "submissions/v6_convnext+swin_fold0+lr.csv").prediction.values

cands = []  # (name, preds, recipe, holdout)
def blend(wc, ws, wl):
    return (f"blend_c{int(wc*100)}_s{int(ws*100)}_lr{int(wl*100)}", (wc*C + ws*S + wl*L).argmax(1),
            f"{wc} ConvNeXt-T(fold0+full+PL) + {ws} Swin-T(fold0+full) + {wl} LogReg", mf1(wc*oC + ws*oS + wl*oL))
sub = lambda v: pd.read_csv(ROOT / f"submissions/{v}.csv").prediction.values
cands.append(("v4_ft_full+fold0_blend", sub("v4_ft_full+fold0_blend"), "submission v4 (0.7 ConvNeXt-T + 0.3 LogReg)", 0.9554))
cands.append(("swin_only", S.argmax(1), "Swin-T fine-tuned only (fold0+full)", mf1(oS)))
cands.append(("convnext_only", C.argmax(1), "ConvNeXt-T fine-tuned only (fold0+full+PL)", mf1(oC)))
cands.append(blend(0.5, 0.5, 0.0))
cands.append(("v5_ft_pseudolabel_ens", sub("v5_ft_pseudolabel_ens"), "submission v5 (0.7 ConvNeXt-T + 0.3 LogReg, +PL model)", 0.9554))
cands.append(blend(0.3, 0.3, 0.4))
cands.append(blend(0.2, 0.4, 0.4))
cands.append(("v6_convnext+swin_fold0+lr", v6, "submission v6: 0.35 ConvNeXt-T(full+PL) + 0.35 Swin-T(fold0) + 0.3 LogReg", 0.9618))
cands.append(blend(0.4, 0.3, 0.3))
cands.append(("v7_" + blend(0.35, 0.35, 0.3)[0],) + blend(0.35, 0.35, 0.3)[1:])  # most trusted: v7
cands += [blend(0.3, 0.5, 0.2), blend(0.4, 0.4, 0.2)]  # spares if something above is dropped
kept, lines = [], []
for name, p, recipe, h in cands:
    if h < 0.93:
        lines.append(f"DROPPED {name}: holdout {h:.4f} < 0.93"); continue
    if len(kept) >= 10:
        lines.append(f"SPARE (not written, 10 already) {name}: holdout {h:.4f}"); continue
    if any((p != q).sum() == 0 for _, q in kept):
        lines.append(f"DROPPED {name}: identical to an earlier candidate"); continue
    kept.append((name, p)); kept_meta = (recipe, h)
    k = len(kept)
    fn = f"c{k:02d}_{name}.csv"
    pd.DataFrame({"image_id": ids, "prediction": p.astype(int)}).to_csv(OUT / fn, index=False)
    lines.append(f"{fn} | {recipe} | fold-0 holdout {h:.4f} | differs from v6 in {(p != v6).sum()} of 352")
(OUT / "list.txt").write_text("Upload in this order (most trusted LAST). Leaderboard counts best of the 10 most recent uploads.\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
