"""comma10k loading: file listing, train/val split, mask caching, torch Dataset."""
import json
from multiprocessing import Pool
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.palette import IGNORE_INDEX, NUM_CLASSES, rgb_to_index

DATA_ROOT = Path("data/comma10k")
CACHE_DIR = Path("data/cache/masks")
STATS_FILE = Path("data/cache/stats.json")
IMG_H, IMG_W = 448, 576

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_split(root=DATA_ROOT):
    """Return (train_names, val_names). Val = file names ending in '9.png'."""
    names = sorted(p.name for p in (root / "masks").glob("*.png") if (root / "imgs" / p.name).exists())
    val = [n for n in names if n.endswith("9.png")]
    train = [n for n in names if not n.endswith("9.png")]
    return train, val


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _convert_one(args):
    """Convert one RGB mask to an index mask; return per-class pixel counts (last slot = unknown)."""
    name, root, cache_dir = args
    out_path = cache_dir / name
    if out_path.exists():
        idx = cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED)
    else:
        idx = rgb_to_index(read_rgb(root / "masks" / name))
        cv2.imwrite(str(out_path), idx)
    counts = np.bincount(idx.ravel(), minlength=256)
    return name, idx.shape, np.append(counts[:NUM_CLASSES], counts[IGNORE_INDEX]).tolist()


def build_cache(names, root=DATA_ROOT, cache_dir=CACHE_DIR, workers=8):
    """Write uint8 class-index PNGs to cache_dir and save pixel statistics to STATS_FILE."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_file, shapes = {}, {}
    with Pool(workers) as pool:
        for name, shape, counts in pool.imap_unordered(_convert_one, [(n, root, cache_dir) for n in names], chunksize=32):
            per_file[name] = counts
            shapes[str(shape)] = shapes.get(str(shape), 0) + 1
    stats = {"per_file": per_file, "shapes": shapes}
    STATS_FILE.write_text(json.dumps(stats))
    return stats


def train_transform():
    return A.Compose([
        A.Resize(IMG_H, IMG_W),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), fill=0, fill_mask=IGNORE_INDEX, p=0.5),
    ])


def val_transform():
    return A.Compose([A.Resize(IMG_H, IMG_W)])


def to_tensor(img):
    """HxWx3 uint8 RGB -> 3xHxW float tensor, ImageNet-normalised."""
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class Comma10k(Dataset):
    def __init__(self, names, transform, root=DATA_ROOT, cache_dir=CACHE_DIR):
        self.names, self.transform, self.root, self.cache_dir = list(names), transform, root, cache_dir

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = read_rgb(self.root / "imgs" / name)
        mask = cv2.imread(str(self.cache_dir / name), cv2.IMREAD_UNCHANGED)
        if img.shape[:2] != mask.shape[:2]:  # a few comma10k frames differ in size; align mask to image
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        out = self.transform(image=img, mask=mask)
        return to_tensor(out["image"]), torch.from_numpy(out["mask"].astype(np.int64))
