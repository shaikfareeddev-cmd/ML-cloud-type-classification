"""CPU feature extraction with torchvision weights (VGG16, Swin-T) at 224 px, 2 TTA views (identity + rot180).
Runs on CPU so it does not compete with GPU fine-tuning. Output: feats/<name>.npy
"""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tvm

ROOT = Path(__file__).parent
torch.set_num_threads(6)
imgs = np.load(ROOT / "cache" / "images_448.npy", mmap_mode="r")
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def vgg16():
    m = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1)
    m.classifier = m.classifier[:-1]  # 4096-d penultimate features
    return m


def swin_t():
    m = tvm.swin_t(weights=tvm.Swin_T_Weights.IMAGENET1K_V1)
    m.head = torch.nn.Identity()
    return m


def vit_b16():
    m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
    m.heads = torch.nn.Identity()
    return m


MODELS = {"tv_vgg16": vgg16, "tv_swin_t": swin_t, "tv_vit_b16": vit_b16}

for name in sys.argv[1:] or MODELS:
    out = ROOT / "feats" / f"{name}.npy"
    if out.exists():
        continue
    m = MODELS[name]().eval()
    feats = []
    with torch.inference_mode():
        for i in range(0, len(imgs), 32):
            x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + 32])).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
            x = (x - mean) / std
            f = (m(x) + m(torch.rot90(x, 2, dims=(2, 3)))) / 2
            feats.append(f.numpy())
            if i % 320 == 0:
                print(name, i, flush=True)
    np.save(out, np.concatenate(feats))
    print(name, "done", flush=True)
