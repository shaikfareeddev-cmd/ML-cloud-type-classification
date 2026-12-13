"""Stage A, step 1: frozen pretrained backbones as feature extractors.
For each image we average the pooled features over the 8 dihedral transforms
(4 rotations x flip) - sky images have no preferred orientation.
Usage: python extract_features.py convnext_small.fb_in22k_ft_in1k_384 ...
Output: feats/<model>.npy (N, D) in cache/manifest.csv order.
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import timm

ROOT = Path(__file__).parent
FEATS = ROOT / "feats"
FEATS.mkdir(exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# model name -> input resolution
MODELS = {
    "convnext_small.fb_in22k_ft_in1k_384": 384,
    "tf_efficientnetv2_s.in21k_ft_in1k": 384,
    "vit_small_patch14_dinov2.lvd142m": 448,
    "vit_base_patch14_dinov2.lvd142m": 448,
    "eva02_small_patch14_336.mim_in22k_ft_in1k": 336,
    "convnext_base.fb_in22k_ft_in1k_384": 384,
    "efficientnet_b0.ra_in1k": 384,
    "resnet50.a1_in1k": 384,
    "vgg16.tv_in1k": 320,
    "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k": 224,
    "swin_base_patch4_window12_384.ms_in22k_ft_in1k": 384,
}

imgs = np.load(ROOT / "cache" / "images_448.npy", mmap_mode="r")


def dihedral(x):
    out = []
    for k in range(4):
        r = torch.rot90(x, k, dims=(2, 3))
        out += [r, torch.flip(r, dims=(3,))]
    return out


@torch.no_grad()
def extract(name, size, bs=8):
    kw = {"img_size": size} if "dinov2" in name or "eva02" in name else {}
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw).to(dev).eval()
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    feats = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).to(dev).permute(0, 3, 1, 2).float() / 255
        if size != x.shape[-1]:
            x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
        x = (x - mean) / std
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            f = torch.stack([m(t).float() for t in dihedral(x)]).mean(0)
        feats.append(f.cpu().numpy())
        if i % 200 == 0:
            print(f"  {name}: {i}/{len(imgs)}", flush=True)
    feats = np.concatenate(feats)
    np.save(FEATS / f"{name}.npy", feats)
    print(name, feats.shape, flush=True)
    del m
    torch.cuda.empty_cache()


if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    for n in names:
        if (FEATS / f"{n}.npy").exists():
            print("skip", n)
            continue
        try:
            extract(n, MODELS[n])
        except Exception as e:
            print("FAILED", n, repr(e), flush=True)
