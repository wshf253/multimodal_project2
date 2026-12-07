"""Build FID reference statistics (npz: mu, sigma).

Default: the 60,000 training-split images (00000-59999) -> cache/fid_stats/ffhq_train60k_clean.npz
  -> for hyperparameter tuning / checkpoint selection (avoids tuning against the test reference statistics).
With --folder, builds statistics for any folder of images.
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from common.data import split_files
from common.fid import extract_features, save_stats, stats_from_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/ffhq/thumbnails128x128")
    ap.add_argument("--folder", default=None, help="compute stats from all PNGs in this folder instead of the split")
    ap.add_argument("--out", default="cache/fid_stats/ffhq_train60k_clean.npz")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.folder:
        files = sorted(Path(args.folder).rglob("*.png"))
        src = args.folder
    else:
        files = split_files(args.data_root, "train")
        src = "ffhq train split 00000-59999"
    print(f"{src}: extracting Inception features from {len(files):,} images")
    feats = extract_features(files, device=args.device, batch_size=args.batch_size,
                             num_workers=args.num_workers, description="fid feats ")
    mu, sigma = stats_from_features(feats)
    save_stats(args.out, mu, sigma, num_images=len(files), source=src)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
