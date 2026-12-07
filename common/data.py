"""FFHQ thumbnails128x128 파일 목록과 고정 split.

split 규칙 (과제 명세):
    train : 파일 번호 00000-59999 (60,000장) -> 모델 학습, latent 정규화 통계
    test  : 파일 번호 60000-69999 (10,000장) -> FID 기준 통계 전용 (학습/재구성 타깃 사용 금지)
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
    """root 아래(하위 폴더 포함)의 PNG를 {파일번호: 경로}로 반환. 예: 00000/00123.png -> 123"""
    root = Path(root)
    files: dict[int, Path] = {}
    for p in root.rglob("*.png"):
        if not p.stem.isdigit():
            continue
        idx = int(p.stem)
        if idx in files:
            raise RuntimeError(f"중복된 파일 번호: {files[idx]} / {p}")
        files[idx] = p
    return files


def split_files(root: str | Path, split: str) -> list[Path]:
    """split('train' | 'test')의 파일 경로를 번호 순으로 반환. 하나라도 빠지면 에러."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    files = index_ffhq(root)
    missing = [i for i in SPLITS[split] if i not in files]
    if missing:
        raise FileNotFoundError(f"{split} split에서 {len(missing)}개 파일 누락 (예: {missing[:5]})")
    return [files[i] for i in SPLITS[split]]


def load_png_uint8(path: str | Path) -> torch.Tensor:
    """PNG -> uint8 텐서 [3, H, W]"""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)


class ImageFiles(Dataset):
    """파일 목록 -> (uint8 [3,H,W], 파일번호)"""

    def __init__(self, files: list[Path]):
        self.files = list(files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        p = self.files[i]
        return load_png_uint8(p), int(p.stem)
