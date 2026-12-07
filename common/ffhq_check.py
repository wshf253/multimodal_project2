"""Check FFHQ thumbnails against the official metadata (ffhq-dataset-v2.json).

Each thumbnail entry lists the file's size and MD5, and an MD5 of its decoded pixels. A file passes when it is
byte-identical to the official PNG ('file'), or when it decodes to exactly the same pixels ('pixels'), which is
what you get from copies that re-saved the PNGs with different compression.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def load_thumbnail_specs(json_path: str | Path) -> dict[int, dict]:
    """{file number: thumbnail entry} from the official metadata JSON."""
    with open(json_path, "rb") as f:
        meta = json.load(f)
    return {int(Path(item["thumbnail"]["file_path"]).stem): item["thumbnail"] for item in meta.values()}


def pixel_md5(path: str | Path) -> str:
    """Same as download_ffhq.py: md5 of np.array(image) (RGB uint8, H x W x 3)."""
    with Image.open(path) as im:
        return hashlib.md5(np.ascontiguousarray(np.asarray(im.convert("RGB")))).hexdigest()


def check_file(path: str | Path, spec: dict) -> str | None:
    """'file' (byte-identical), 'pixels' (same decoded pixels), or None (missing, unreadable or different)."""
    path = Path(path)
    if not path.is_file():
        return None
    data = path.read_bytes()
    if len(data) == spec.get("file_size") and hashlib.md5(data).hexdigest() == spec.get("file_md5"):
        return "file"
    if spec.get("pixel_md5"):
        try:
            if pixel_md5(path) == spec["pixel_md5"]:
                return "pixels"
        except Exception:                      # truncated / not an image
            return None
    return None


def check_many(pairs: list[tuple[Path, dict]], workers: int = 8) -> list[str | None]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda ps: check_file(*ps), pairs, chunksize=256))
