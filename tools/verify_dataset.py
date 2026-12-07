"""Check that FFHQ thumbnails128x128 is complete: 70,000 images, numbered 00000-69999, 128x128 RGB.

With --full, every image is opened and, if the official metadata JSON is present, its MD5 is checked against it.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import _bootstrap  # noqa: F401
from PIL import Image

from common.data import NUM_IMAGES, SPLITS, index_ffhq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/ffhq/thumbnails128x128")
    ap.add_argument("--full", action="store_true", help="open all 70,000 images to check size/mode/MD5 (~1 min)")
    ap.add_argument("--json", default="data/ffhq/ffhq-dataset-v2.json", help="official metadata JSON for MD5 checks")
    args = ap.parse_args()

    files = index_ffhq(args.data_root)
    print(f"PNGs found: {len(files):,}")
    missing = sorted(set(range(NUM_IMAGES)) - set(files))
    extra = sorted(set(files) - set(range(NUM_IMAGES)))
    for name, rng in SPLITS.items():
        n = sum(1 for i in rng if i in files)
        print(f"  {name:5s}: {n:,} / {len(rng):,}  (files {rng.start:05d}-{rng.stop - 1:05d})")
    if missing:
        raise SystemExit(f"{len(missing)} images missing (e.g. {missing[:10]}) -> rerun download_data.sh.")
    if extra:
        print(f"[warning] {len(extra)} out-of-range numbers: {extra[:5]}")

    check = list(files.values()) if args.full else random.Random(0).sample(list(files.values()), 500)
    bad = []
    for p in check:
        with Image.open(p) as im:
            if im.size != (128, 128) or im.mode != "RGB":
                bad.append((p, im.size, im.mode))
    if bad:
        raise SystemExit(f"{len(bad)} images with the wrong format: {bad[:5]}")
    print(f"format check passed ({len(check):,} images checked)")

    if args.full and Path(args.json).is_file():
        with open(args.json, "rb") as f:
            md5 = {int(Path(item["thumbnail"]["file_path"]).stem): item["thumbnail"]["file_md5"]
                   for item in json.load(f).values()}
        wrong = [p for i, p in files.items() if hashlib.md5(p.read_bytes()).hexdigest() != md5.get(i)]
        if wrong:
            raise SystemExit(f"{len(wrong)} images differ from the official MD5 (e.g. {wrong[:5]}) -> delete them and "
                             "rerun download_data.sh.")
        print(f"MD5 check passed: all {len(files):,} images match the official metadata")
    elif args.full:
        print(f"[warning] {args.json} not found; skipped the MD5 check")
    print("Data is ready!")


if __name__ == "__main__":
    main()
