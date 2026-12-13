"""Predict cloud classes for a folder of sky images with the saved ensemble in models/.

    python predict.py --images skyclass-dataset/images --out submission_new.csv [--manifest list.csv]

- Preprocessing matches training: RGBA composited onto black (RGB/JPG also fine), resized to 448 (bicubic),
  then to each model's input size; 8-way dihedral TTA (4 rotations x horizontal flip).
- Ensemble (models/config.json): 0.35 * fine-tuned ConvNeXt-Tiny (mean of checkpoints) + 0.35 * fine-tuned Swin-Tiny
  + 0.3 * LogReg on frozen ConvNeXt-S + DINOv2-S features. Missing checkpoints are skipped and weights renormalised.
- Output: image_id,prediction  (image_id = file name without extension, prediction = int 0-6).
"""
import argparse, json, time, zipfile, tempfile, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
import joblib
from PIL import Image

ROOT = Path(__file__).parent
dev = "cuda" if torch.cuda.is_available() else "cpu"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


SKY_MASK = None


def load_image(p, size):
    """Training-identical for RGBA PNGs (composite onto black, bicubic resize).
    Images without real transparency (RGB/JPG/grayscale) get the circular sky mask learned from the training alpha."""
    global SKY_MASK
    im = Image.open(p)
    im.load()
    has_alpha = False
    if im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA")
        has_alpha = np.asarray(im)[..., 3].min() < 255
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, im)
    arr = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))
    if not has_alpha:
        if SKY_MASK is None:
            mp = ROOT / "models" / f"sky_mask_{size}.npy"
            SKY_MASK = np.load(mp) if mp.exists() else np.ones((size, size), np.float32)
        arr = (arr.astype(np.float32) * SKY_MASK[..., None]).round().clip(0, 255).astype(np.uint8)
    return arr


def dihedral(x):
    out = []
    for k in range(4):
        r = torch.rot90(x, k, dims=(2, 3))
        out += [r, torch.flip(r, dims=(3,))]
    return out


def batches(imgs, bs):
    for i in range(0, len(imgs), bs):
        yield torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).to(dev).permute(0, 3, 1, 2).float() / 255


def norm_fn(model):
    c = model.pretrained_cfg
    mean = torch.tensor(c["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(c["std"], device=dev).view(1, 3, 1, 1)
    return lambda t: (t - mean) / std


@torch.no_grad()
def frozen_features(name, size, imgs, bs=8):
    kw = {"img_size": size} if "dinov2" in name else {}
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw).to(dev).eval()
    nrm = norm_fn(m)
    out = []
    for x in batches(imgs, bs):
        if size != x.shape[-1]:
            x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
        x = nrm(x)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            f = torch.stack([m(t).float() for t in dihedral(x)]).mean(0)
        out.append(f.cpu().numpy())
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    f = np.concatenate(out)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


@torch.no_grad()
def finetuned_proba(arch, ckpt, size, imgs, bs=16):
    kw = {"img_size": size} if ("swin" in arch or "vit" in arch) else {}
    m = timm.create_model(arch, pretrained=False, num_classes=7, **kw)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m = m.to(dev).eval()
    nrm = norm_fn(m)
    out = []
    for x in batches(imgs, bs):
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            p = torch.stack([m(nrm(t)).float().softmax(1) for t in dihedral(x)]).mean(0)
        out.append(p.cpu().numpy())
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with the images")
    ap.add_argument("--out", default="submission_new.csv")
    ap.add_argument("--manifest", help="optional CSV with an image_id column (and optional split column); only these are predicted")
    ap.add_argument("--splits", default="validation,test", help="if the manifest has a split column, keep these splits")
    args = ap.parse_args()
    t0 = time.time()
    cfg = json.load(open(ROOT / "models" / "config.json"))
    src = Path(args.images)
    if src.is_file() and src.suffix.lower() == ".zip":  # zip -> temp folder
        tmp = Path(tempfile.mkdtemp(prefix="sky_"))
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        print(f"extracted {src.name} to {tmp}", flush=True)
        src = tmp
    files = {}
    for p in sorted(src.rglob("*")):  # recursive search
        if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith("._") and "__MACOSX" not in p.parts:
            if p.stem in files:
                print(f"WARNING duplicate image id {p.stem}: keeping {files[p.stem]}, ignoring {p}", flush=True)
                continue
            files[p.stem] = p
    ids = sorted(files)
    if args.manifest:
        man = pd.read_csv(args.manifest)
        if "split" in man.columns and args.splits:
            man = man[man.split.isin(args.splits.split(","))]
        if "path" in man.columns:  # resolve manifest paths relative to the images folder
            for i, rel in zip(man.image_id, man.path):
                for cand in (src / str(rel), src / Path(str(rel)).name, src.parent / str(rel)):
                    if cand.is_file():
                        files[i] = cand
                        break
        missing = [i for i in man.image_id if i not in files]
        if missing:
            print(f"WARNING {len(missing)} manifest images not found, e.g. {missing[:3]}", flush=True)
        ids = [i for i in man.image_id if i in files]
    print(f"{len(ids)} images, device={dev}", flush=True)
    S = cfg["cache_resize"]
    loaded, ok_ids, bad = [], [], []
    for i in ids:
        try:
            loaded.append(load_image(files[i], S)); ok_ids.append(i)
        except Exception as e:
            bad.append(i); print(f"ERROR reading {files[i]}: {e!r} (skipped)", flush=True)
    if bad:
        Path(args.out).with_suffix(".unreadable.txt").write_text("\n".join(f"{i}\t{files[i]}" for i in bad))
    ids = ok_ids
    imgs = np.stack(loaded)

    fz = cfg["frozen"]
    X = np.concatenate([frozen_features(n, s, imgs) for n, s in fz["backbones"].items()], 1)
    p_lin = joblib.load(ROOT / fz["classifier"]).predict_proba(X)
    print(f"frozen LogReg done ({time.time()-t0:.0f}s)", flush=True)

    # weighted blend of every fine-tuned group whose checkpoints exist + frozen LogReg; weights renormalised
    parts, weights = [p_lin], [cfg["blend"]["frozen_linear"]]
    for g in cfg["finetuned_groups"]:
        ckpts = [ROOT / c for c in g["checkpoints"] if (ROOT / c).exists()]
        if not ckpts:
            print(f"WARNING: no checkpoints for {g['arch']}, skipping it", flush=True)
            continue
        parts.append(np.mean([finetuned_proba(g["arch"], c, g["img_size"], imgs) for c in ckpts], 0))
        weights.append(g["weight"])
        print(f"{g['arch']}: used {[c.name for c in ckpts]} ({time.time()-t0:.0f}s)", flush=True)
    np.savez(Path(args.out).with_suffix(".members.npz"), ids=np.array(ids), logreg=p_lin,
             **{f"ft{k}": v for k, v in enumerate(parts[1:])})  # per-member probabilities for variant CSVs
    weights = np.array(weights) / sum(weights)
    P = sum(w * p for w, p in zip(weights, parts))
    print("blend weights (LogReg first):", np.round(weights, 3).tolist(), flush=True)

    sub = pd.DataFrame({"image_id": ids, "prediction": P.argmax(1).astype(int)}).sort_values("image_id")
    sub.to_csv(args.out, index=False)
    np.save(Path(args.out).with_suffix(".proba.npy"), P)
    dt = time.time() - t0
    print(f"wrote {args.out}: {len(sub)} rows in {dt:.0f}s ({dt/max(len(sub),1):.2f} s/image); counts per class 0-6: {np.bincount(sub.prediction, minlength=7).tolist()}")
    if bad:
        print(f"{len(bad)} unreadable files listed in {Path(args.out).with_suffix('.unreadable.txt')}")


if __name__ == "__main__":
    main()
