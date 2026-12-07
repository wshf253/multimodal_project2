"""Saving generated images / checking the submission format (128x128, RGB, 8-bit PNG)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def save_uint8_batch(imgs: torch.Tensor, out_dir: str | Path, start_idx: int, digits: int = 5) -> list[Path]:
    """uint8 [B,3,H,W] -> out_dir/{start_idx+i:05d}.png"""
    assert imgs.dtype == torch.uint8 and imgs.ndim == 4 and imgs.shape[1] == 3, imgs.shape
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = imgs.permute(0, 2, 3, 1).cpu().numpy()
    paths = []
    for i, a in enumerate(arr):
        p = out_dir / f"{start_idx + i:0{digits}d}.png"
        Image.fromarray(a, mode="RGB").save(p)
        paths.append(p)
    return paths


def save_grid(imgs: torch.Tensor, path: str | Path, nrow: int) -> None:
    """uint8 [N,3,H,W] -> one grid PNG (for the report / previews)"""
    n, c, h, w = imgs.shape
    ncol = nrow
    nr = (n + ncol - 1) // ncol
    canvas = np.full((nr * h, ncol * w, 3), 255, dtype=np.uint8)
    arr = imgs.permute(0, 2, 3, 1).cpu().numpy()
    for i, a in enumerate(arr):
        r, q = divmod(i, ncol)
        canvas[r * h:(r + 1) * h, q * w:(q + 1) * w] = a
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


def check_png_folder(folder: str | Path, expected: int | None = None, size: int = 128) -> list[Path]:
    """Check that every PNG in the folder is size x size RGB 8-bit and that the count equals expected."""
    files = sorted(Path(folder).glob("*.png"))
    others = [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() != ".png"]
    errors = []
    if expected is not None and len(files) != expected:
        errors.append(f"PNG count {len(files)} != expected {expected}")
    if others:
        errors.append(f"{len(others)} non-PNG files (e.g. {others[0].name})")
    for p in files:
        with Image.open(p) as im:
            if im.size != (size, size) or im.mode != "RGB":
                errors.append(f"{p.name}: size={im.size}, mode={im.mode}")
                if len(errors) > 10:
                    break
    if errors:
        raise ValueError("Submission format errors:\n  " + "\n  ".join(errors))
    return files
