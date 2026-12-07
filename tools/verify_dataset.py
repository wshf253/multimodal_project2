"""FFHQ thumbnails128x128 이 온전한지 검사: 70,000장, 번호 00000-69999, 128x128 RGB."""
import argparse
import random

import _bootstrap  # noqa: F401
from PIL import Image

from common.data import NUM_IMAGES, SPLITS, index_ffhq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/ffhq/thumbnails128x128")
    ap.add_argument("--full", action="store_true", help="70,000장 전부 열어서 크기/모드 검사 (약 1분)")
    args = ap.parse_args()

    files = index_ffhq(args.data_root)
    print(f"찾은 PNG: {len(files):,}장")
    missing = sorted(set(range(NUM_IMAGES)) - set(files))
    extra = sorted(set(files) - set(range(NUM_IMAGES)))
    for name, rng in SPLITS.items():
        n = sum(1 for i in rng if i in files)
        print(f"  {name:5s}: {n:,} / {len(rng):,}  (파일 번호 {rng.start:05d}-{rng.stop - 1:05d})")
    if missing:
        raise SystemExit(f"누락 {len(missing)}장 (예: {missing[:10]}) -> download_data.sh 를 다시 실행하세요.")
    if extra:
        print(f"[경고] 범위 밖 번호 {len(extra)}개: {extra[:5]}")

    check = list(files.values()) if args.full else random.Random(0).sample(list(files.values()), 500)
    bad = []
    for p in check:
        with Image.open(p) as im:
            if im.size != (128, 128) or im.mode != "RGB":
                bad.append((p, im.size, im.mode))
    if bad:
        raise SystemExit(f"형식 이상 {len(bad)}장: {bad[:5]}")
    print(f"형식 검사 통과 ({len(check):,}장 확인). 데이터 준비 완료!")


if __name__ == "__main__":
    main()
