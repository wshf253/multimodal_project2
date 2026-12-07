#!/usr/bin/env bash
# FFHQ thumbnails128x128 (70,000 PNG, 약 2GB) + FLUX autoencoder 다운로드
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

# ---------------------------------------------------------------- 1) FLUX AE
# 과제 지정 출처: https://huggingface.co/diffusers/FLUX.1-vae (diffusers 형식, 약 160MB)
# 401/403 오류가 나면 `hf auth login` 후 다시 실행하세요.
hf download diffusers/FLUX.1-vae --local-dir checkpoints/flux-vae
ls -lh checkpoints/flux-vae

# ---------------------------------------------------------------- 2) FFHQ thumbnails
# NVIDIA 공식 스크립트가 Google Drive에서 메타데이터 JSON(약 255MB) → PNG 70,000장을 받습니다.
# 이미 받은 파일은 건너뛰므로, 중간에 실패(Drive quota 등)하면 그냥 다시 실행하면 이어받습니다.
mkdir -p data/ffhq
curl -fsSL -o data/ffhq/download_ffhq.py \
  https://raw.githubusercontent.com/NVlabs/ffhq-dataset/master/download_ffhq.py
(
  cd data/ffhq
  for attempt in 1 2 3 4 5; do
    if python download_ffhq.py --thumbs --num_threads 16; then break; fi
    echo "[download] 실패 (attempt ${attempt}) - 10분 후 재시도합니다 (Ctrl+C로 중단 가능)"
    sleep 600
  done
)

# ---------------------------------------------------------------- 3) 확인
python tools/verify_dataset.py --data_root data/ffhq/thumbnails128x128
