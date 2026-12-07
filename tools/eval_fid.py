"""Compute the FID of a folder of generated images (+ submission format check).

Example:
  python tools/eval_fid.py --folder outputs/flow/fid10k \
      --ref_stats cache/fid_stats/ffhq_train60k_clean.npz cache/fid_stats/ffhq_test10k_clean.npz

* Final reported numbers: tools/clean_fid_test.py eval (clean-fid's own compute_fid vs the test statistics).
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from common.fid import extract_features, frechet_distance, load_stats, stats_from_features
from common.imageio import check_png_folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--ref_stats", nargs="+", required=True)
    ap.add_argument("--expected", type=int, default=10_000, help="expected image count (0 = skip the check)")
    ap.add_argument("--out_json", default=None, help="where to save the result (default: <folder>/../fid_<folder name>.json)")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    files = check_png_folder(args.folder, expected=args.expected or None)
    print(f"format check passed: {len(files):,} images (128x128 RGB PNG)")
    mu, sigma = stats_from_features(extract_features(files, device=args.device, batch_size=args.batch_size,
                                                     num_workers=args.num_workers, description="gen feats "))
    result = {"folder": str(args.folder), "num_images": len(files), "fid": {}}
    for ref in args.ref_stats:
        v = frechet_distance(mu, sigma, *load_stats(ref))
        result["fid"][Path(ref).name] = v
        print(f"FID vs {Path(ref).name}: {v:.3f}")

    folder = Path(args.folder)
    out_json = Path(args.out_json) if args.out_json else folder.parent / f"fid_{folder.name}.json"
    out_json.write_text(json.dumps(result, indent=2))
    print(f"saved: {out_json}")


if __name__ == "__main__":
    main()
