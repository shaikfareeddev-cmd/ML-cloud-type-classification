"""v7: 0.35 * mean(ConvNeXt-T fold0, full s0, pseudo-label s1) + 0.35 * mean(Swin-T fold0, full s0) + 0.3 * LogReg."""
import numpy as np, pandas as pd

man = pd.read_csv("cache/manifest.csv")
hid = man.split != "train"
ld = lambda f: np.load(f)
C = np.mean([ld("hidden_proba_ft_convnext_tiny_384_e15.npy"),
             ld("hidden_proba_ft_convnext_tiny_384_e15_full_s0.npy"),
             ld("hidden_proba_ft_convnext_tiny_384_e15_pl_full_s1.npy")], 0)
S = np.mean([ld("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15.npy"),
             ld("hidden_proba_ft_swin_tiny_patch4_window7_224_448_e15_full_s0.npy")], 0)
L = ld("hidden_proba_linear.npy")
H = 0.35 * C + 0.35 * S + 0.3 * L
np.save("hidden_proba_v7.npy", H)
sub = pd.DataFrame({"image_id": man.image_id[hid].values, "prediction": H.argmax(1)})
sub.to_csv("submissions/v7_2convnext3+2swin+lr.csv", index=False)
for v in ["v5_ft_pseudolabel_ens", "v6_convnext+swin_fold0+lr"]:
    o = pd.read_csv(f"submissions/{v}.csv")
    print(f"changed vs {v}: {(o.prediction.values != sub.prediction.values).sum()}")
print("counts", np.bincount(H.argmax(1), minlength=7))
