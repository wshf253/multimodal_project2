"""생성 이미지 폴더의 FID 계산 (+ 제출 형식 검사).

예)
  python tools/eval_fid.py --folder outputs/flow/fid10k \
      --ref_stats cache/fid_stats/ffhq_train60k_clean.npz stats/<제공_test_통계>.npz

* 최종 보고 수치는 과제에서 제공한 평가 스크립트로 한 번 더 계산해 일치하는지 확인하세요.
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
    ap.add_argument("--expected", type=int, default=10_000, help="기대 이미지 수 (0이면 검사 안 함)")
    ap.add_argument("--out_json", default=None, help="결과 저장 경로 (기본: <folder>/../fid_<폴더명>.json)")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    files = check_png_folder(args.folder, expected=args.expected or None)
    print(f"형식 검사 통과: {len(files):,}장 (128x128 RGB PNG)")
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
    print(f"저장: {out_json}")


if __name__ == "__main__":
    main()
