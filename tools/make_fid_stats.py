"""FID 기준 통계(npz: mu, sigma) 만들기.

기본: 학습 split(00000-59999) 60,000장 -> cache/fid_stats/ffhq_train60k_clean.npz
  -> 하이퍼파라미터 튜닝 / 체크포인트 선택용. (테스트 기준 통계에 맞춰 튜닝하는 것을 피하기 위함)
--folder 를 주면 임의의 이미지 폴더의 통계를 만듭니다.
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from common.data import split_files
from common.fid import extract_features, save_stats, stats_from_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/ffhq/thumbnails128x128")
    ap.add_argument("--folder", default=None, help="split 대신 이 폴더의 PNG 전체로 통계 계산")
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
    print(f"{src}: {len(files):,}장에서 Inception 특징 추출")
    feats = extract_features(files, device=args.device, batch_size=args.batch_size,
                             num_workers=args.num_workers, description="fid feats ")
    mu, sigma = stats_from_features(feats)
    save_stats(args.out, mu, sigma, num_images=len(files), source=src)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
