"""Stage B: fine-tune a pretrained backbone with 5-fold CV on train.
Heavy rotation/flip/colour augmentation, weighted CE + label smoothing, AMP (fits a 4 GB GPU).
Each fold model predicts its held-out fold (OOF) and the hidden images with 8x dihedral TTA.
Usage: python finetune.py [model] [img_size] [epochs] [batch]
Output: oof_ft_<tag>.npy, hidden_proba_ft_<tag>.npy, submission_finetune.csv
"""
import sys, time, math, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

ROOT = Path(__file__).parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "convnext_tiny.fb_in22k_ft_in1k_384"
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 320
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
BS = int(sys.argv[4]) if len(sys.argv) > 4 else 16
MODE = sys.argv[5] if len(sys.argv) > 5 else "all"  # "all" = 5 folds, "0" = one fold, "full" = train on all train data
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 0
TAG = MODEL.split(".")[0] + f"_{SIZE}_e{EPOCHS}" + ("_pl" if os.environ.get("PSEUDO") else "")
dev = "cuda"
torch.backends.cudnn.benchmark = True

man = pd.read_csv(ROOT / "cache" / "manifest.csv")
imgs = np.load(ROOT / "cache" / "images_448.npy")
tr_idx = np.where(man.split == "train")[0]
hid_idx = np.where(man.split != "train")[0]
y_all = man.label.fillna(-1).astype(int).to_numpy()
import os
PSEUDO = os.environ.get("PSEUDO")  # path to hidden-set probabilities; confident ones join training in full mode
if PSEUDO:
    _ph = np.load(ROOT / PSEUDO)
    _keep = _ph.max(1) >= float(os.environ.get("PSEUDO_TH", "0.9"))
    y_all[hid_idx[_keep]] = _ph[_keep].argmax(1)
    tr_idx = np.concatenate([tr_idx, hid_idx[_keep]])
    print(f"pseudo-labels: added {_keep.sum()} of {len(hid_idx)} hidden images", flush=True)
y = y_all[tr_idx]
mf1 = lambda a, b: f1_score(a, b, labels=range(7), average="macro", zero_division=0)


def to_gpu(idx):
    x = torch.from_numpy(imgs[idx]).to(dev).permute(0, 3, 1, 2).float() / 255
    return x


def augment(x):
    """GPU augmentation: random rotation (any angle, around the zenith), flip, scale, colour jitter."""
    B = x.shape[0]
    ang = torch.rand(B, device=dev) * 2 * math.pi
    sc = 1 / (0.9 + 0.25 * torch.rand(B, device=dev))  # zoom 0.9-1.15
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([cos * flip, -sin, torch.zeros_like(cos)], 1),
                         torch.stack([sin * flip, cos, torch.zeros_like(cos)], 1)], 1)
    grid = F.affine_grid(theta, (B, 3, SIZE, SIZE), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    b = 1 + 0.25 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    c = 1 + 0.25 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    s = 1 + 0.3 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * c + m
    x = x * b
    g = x.mean(1, keepdim=True)
    x = (x - g) * s + g
    return x.clamp(0, 1)


def resize(x):
    return F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)


def dihedral(x):
    out = []
    for k in range(4):
        r = torch.rot90(x, k, dims=(2, 3))
        out += [r, torch.flip(r, dims=(3,))]
    return out


@torch.no_grad()
def predict(model, idx, norm):
    model.eval()
    P = []
    for i in range(0, len(idx), BS):
        x = resize(to_gpu(idx[i:i + BS]))
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.stack([model(norm(t)).float().softmax(1) for t in dihedral(x)]).mean(0)
        P.append(p.cpu().numpy())
    return np.concatenate(P)


def run_fold(fold, a, b):
    kw = {"img_size": SIZE} if ("swin" in MODEL or "vit" in MODEL) else {}
    model = timm.create_model(MODEL, pretrained=True, num_classes=7, drop_path_rate=0.2, **kw).to(dev)
    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    norm = lambda t: (t - mean) / std
    cnt = np.bincount(y[a], minlength=7)
    w = torch.tensor((len(a) / (7 * cnt)) ** 0.5, dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    steps = EPOCHS * math.ceil(len(a) / BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    ta, tb = tr_idx[a], tr_idx[b]
    rng = np.random.default_rng(fold)
    for ep in range(EPOCHS):
        model.train()
        t0 = time.time()
        perm = rng.permutation(len(ta))
        tot = 0
        for i in range(0, len(perm) - BS + 1, BS):
            j = perm[i:i + BS]
            x = augment(to_gpu(ta[j]))
            yy = torch.from_numpy(y[a][j]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(norm(x)), yy)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        msg = f"fold {fold} ep {ep+1}/{EPOCHS} loss {tot / (len(perm)//BS):.3f} {time.time()-t0:.0f}s"
        if len(b) and (ep == EPOCHS - 1 or ep % 3 == 2):
            pv = predict(model, tb, norm)
            msg += f" val macro-F1 {mf1(y[b], pv.argmax(1)):.4f}"
        print(msg, flush=True)
    pv = predict(model, tb, norm) if len(b) else None
    ph = predict(model, hid_idx, norm)
    if not len(b):  # full-data model: save checkpoint for predict.py
        (ROOT / "models").mkdir(exist_ok=True)
        torch.save(model.state_dict(), ROOT / "models" / f"{TAG}_full_s{SEED}.pt")
    del model, opt
    torch.cuda.empty_cache()
    return pv, ph


if __name__ == "__main__":
    print("model", MODEL, "size", SIZE, "epochs", EPOCHS, "bs", BS, flush=True)
    ff = ROOT / "cache" / "folds.npy"  # same grouped folds as train_linear.py
    if ff.exists():
        _f = np.load(ff)
        splits = [(np.where(_f != k)[0], np.where(_f == k)[0]) for k in range(5)]
    else:
        splits = list(StratifiedKFold(5, shuffle=True, random_state=0).split(tr_idx, y))
    torch.manual_seed(SEED)
    if MODE == "full":
        _, ph = run_fold(100 + SEED, np.arange(len(tr_idx)), np.array([], int))
        np.save(ROOT / f"hidden_proba_ft_{TAG}_full_s{SEED}.npy", ph)
        pd.DataFrame({"image_id": man.image_id.to_numpy()[hid_idx], "prediction": ph.argmax(1)}).to_csv(
            ROOT / f"submission_ft_{TAG}_full_s{SEED}.csv", index=False)
        print("FULL done", TAG, flush=True)
        sys.exit()
    if MODE != "all":
        splits = [splits[int(k)] for k in MODE.split(",")]
    n_lab = int((man.split == "train").sum())
    if len(tr_idx) > n_lab:  # pseudo-labelled hidden images always join the training part of each fold
        extra = np.arange(n_lab, len(tr_idx))
        splits = [(np.concatenate([a, extra]), b) for a, b in splits]
    oof = np.zeros((len(tr_idx), 7))
    hid = np.zeros((len(hid_idx), 7))
    for fold, (a, b) in enumerate(splits):
        pv, ph = run_fold(fold, a, b)
        oof[b] = pv
        hid += ph
        print(f"FOLD {fold} macro-F1 {mf1(y[b], pv.argmax(1)):.4f}", flush=True)
        np.save(ROOT / f"oof_ft_{TAG}.npy", oof[:int((man.split == "train").sum())])
        np.save(ROOT / f"hidden_proba_ft_{TAG}.npy", hid / (fold + 1))
    hid /= len(splits)
    if MODE != "all":
        sys.exit()
    s = mf1(y, oof.argmax(1))
    print(f"FINETUNE {TAG} OOF macro-F1 = {s:.4f}")
    print("per-class F1:", np.round(f1_score(y, oof.argmax(1), labels=range(7), average=None), 3))
    pd.DataFrame({"image_id": man.image_id.to_numpy()[hid_idx], "prediction": hid.argmax(1)}).to_csv(
        ROOT / "submission_finetune.csv", index=False)
