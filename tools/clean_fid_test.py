"""Official FID protocol: clean-fid with statistics of the 10,000 FFHQ test images (files 60000-69999) as the reference.

Both steps call clean-fid's own API, so the reported number comes from clean-fid itself:

    # 1) once: reference statistics of the test split (fid.make_custom_stats)
    uv run python tools/clean_fid_test.py make-stats
    #    -> clean-fid custom stats "ffhq_test10k" (inside the installed clean-fid package)
    #    -> a copy at cache/fid_stats/ffhq_test10k_clean.npz, used for the test FID logged during training

    # 2) FID of a folder of 10,000 generated PNGs (fid.compute_fid, mode="clean", dataset_split="custom")
    uv run python tools/clean_fid_test.py eval --folder outputs/flow/fid

The test images are only read to compute these statistics; they are never used for training or tuning.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from common.data import split_files
from common.imageio import check_png_folder

NAME = "ffhq_test10k"
MODE = "clean"


def clean_fid_stats_path() -> Path:
    import cleanfid
    return Path(os.path.dirname(cleanfid.__file__)) / "stats" / f"{NAME}_{MODE}_custom_na.npz"


def make_stats(args):
    import torch
    from cleanfid import fid

    files = split_files(args.data_root, "test")                     # 60000-69999 only
    link_dir = Path(args.link_dir)
    link_dir.mkdir(parents=True, exist_ok=True)
    for p in files:                                                 # a folder with exactly the 10,000 test images
        link = link_dir / p.name
        if not link.exists():
            link.symlink_to(p.resolve())
    n = len(list(link_dir.glob("*.png")))
    assert n == 10_000, f"{link_dir} holds {n} PNGs, expected 10,000"

    if fid.test_stats_exists(NAME, mode=MODE):
        if not args.force:
            print(f"clean-fid stats '{NAME}' already exist ({clean_fid_stats_path()}); use --force to rebuild")
        else:
            fid.remove_custom_stats(NAME, mode=MODE)
    if not fid.test_stats_exists(NAME, mode=MODE):
        print(f"computing clean-fid reference statistics '{NAME}' from {n:,} test images ...")
        fid.make_custom_stats(NAME, str(link_dir), mode=MODE, num_workers=args.num_workers,
                              batch_size=args.batch_size, device=torch.device(args.device))

    d = np.load(clean_fid_stats_path())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, mu=d["mu"], sigma=d["sigma"], source="clean-fid make_custom_stats, FFHQ 60000-69999")
    print(f"saved: {clean_fid_stats_path()}\n       {out} (copy for training-time FID)")


def evaluate(args):
    import torch
    from cleanfid import fid

    if not fid.test_stats_exists(NAME, mode=MODE):
        if Path(args.stats_copy).is_file():                         # e.g. after reinstalling the environment
            clean_fid_stats_path().parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(args.stats_copy, clean_fid_stats_path())
            print(f"restored clean-fid stats '{NAME}' from {args.stats_copy}")
        else:
            raise SystemExit(f"clean-fid stats '{NAME}' not found; run `uv run python tools/clean_fid_test.py make-stats`")

    files = check_png_folder(args.folder, expected=args.expected or None)
    print(f"format check passed: {len(files):,} images (128x128 RGB PNG)")
    score = fid.compute_fid(str(args.folder), dataset_name=NAME, mode=MODE, dataset_split="custom",
                            num_workers=args.num_workers, batch_size=args.batch_size, device=torch.device(args.device))
    print(f"clean-fid FID vs {NAME} (test 60000-69999): {score:.3f}")
    folder = Path(args.folder)
    out_json = Path(args.out_json) if args.out_json else folder.parent / f"clean_fid_test_{folder.name}.json"
    out_json.write_text(json.dumps({"folder": str(folder), "num_images": len(files), "reference": NAME,
                                    "mode": MODE, "fid": score}, indent=2))
    print(f"saved: {out_json}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-stats", help="build the test-split reference statistics with clean-fid")
    m.add_argument("--data_root", default="data/ffhq/thumbnails128x128")
    m.add_argument("--link_dir", default="data/ffhq/test10k", help="folder of symlinks to the 10,000 test images")
    m.add_argument("--out", default="cache/fid_stats/ffhq_test10k_clean.npz")
    m.add_argument("--force", action="store_true")
    e = sub.add_parser("eval", help="clean-fid FID of a folder of generated images vs the test statistics")
    e.add_argument("--folder", required=True)
    e.add_argument("--expected", type=int, default=10_000, help="expected image count (0 = skip the check)")
    e.add_argument("--stats_copy", default="cache/fid_stats/ffhq_test10k_clean.npz")
    e.add_argument("--out_json", default=None)
    for p in (m, e):
        p.add_argument("--batch_size", type=int, default=128)
        p.add_argument("--num_workers", type=int, default=8)
        p.add_argument("--device", default="cuda")
    args = ap.parse_args()
    make_stats(args) if args.cmd == "make-stats" else evaluate(args)


if __name__ == "__main__":
    main()
