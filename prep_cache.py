"""Step 0: load every image once, composite RGBA onto black, resize to 448x448, save as one uint8 array.
Output: cache/images_448.npy (N,448,448,3) in manifest order + cache/manifest.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).parent
DATA = ROOT / "skyclass-dataset"
OUT = ROOT / "cache"
OUT.mkdir(exist_ok=True)
SIZE = 448

man = pd.read_csv(DATA / "manifest.csv")


def load(p):
    im = Image.open(DATA / p).convert("RGBA")
    bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
    rgb = Image.alpha_composite(bg, im).convert("RGB")
    return np.asarray(rgb.resize((SIZE, SIZE), Image.BICUBIC))


with ThreadPoolExecutor(8) as ex:
    imgs = list(ex.map(load, man.path))
arr = np.stack(imgs)
np.save(OUT / f"images_{SIZE}.npy", arr)
man.to_csv(OUT / "manifest.csv", index=False)
print(arr.shape, man.split.value_counts().to_dict())
print("train label counts:", man[man.split == "train"].label.value_counts().sort_index().to_dict())
