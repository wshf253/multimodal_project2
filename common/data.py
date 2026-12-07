"""File list and fixed split for FFHQ thumbnails128x128.

Split rules (assignment spec):
    train : files 00000-59999 (60,000 images) -> model training, latent normalization statistics
    test  : files 60000-69999 (10,000 images) -> FID reference statistics only (never training or reconstruction targets)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

NUM_IMAGES = 70_000
SPLITS = {"train": range(0, 60_000), "test": range(60_000, 70_000)}


def index_ffhq(root: str | Path) -> dict[int, Path]:
    """Return the PNGs under root (including subfolders) as {file number: path}. e.g. 00000/00123.png -> 123"""
    root = Path(root)
    files: dict[int, Path] = {}
    for p in root.rglob("*.png"):
        if not p.stem.isdigit():
            continue
        idx = int(p.stem)
        if idx in files:
            raise RuntimeError(f"Duplicate file number: {files[idx]} / {p}")
        files[idx] = p
    return files


def split_files(root: str | Path, split: str) -> list[Path]:
    """Return file paths of a split ('train' | 'test') in index order. Raises if any is missing."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    files = index_ffhq(root)
    missing = [i for i in SPLITS[split] if i not in files]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing from the {split} split (e.g. {missing[:5]})")
    return [files[i] for i in SPLITS[split]]


def load_png_uint8(path: str | Path) -> torch.Tensor:
    """PNG -> uint8 tensor [3, H, W]"""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)


class ImageFiles(Dataset):
    """File list -> (uint8 [3,H,W], file number)"""

    def __init__(self, files: list[Path]):
        self.files = list(files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        p = self.files[i]
        return load_png_uint8(p), int(p.stem)
