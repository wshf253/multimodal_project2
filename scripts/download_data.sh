#!/usr/bin/env bash
# Download FFHQ thumbnails128x128 (70,000 PNGs, ~2 GB) + the FLUX autoencoder
set -euo pipefail
cd "$(dirname "$0")/.."

# ---------------------------------------------------------------- 1) FLUX AE
# Course-specified source: https://huggingface.co/diffusers/FLUX.1-vae (diffusers format, ~160 MB)
# On a 401/403 error, run `uv run hf auth login` and try again.
uv run hf download diffusers/FLUX.1-vae --local-dir checkpoints/flux-vae
ls -lh checkpoints/flux-vae

# ---------------------------------------------------------------- 2) FFHQ thumbnails
# Same source as NVIDIA's download_ffhq.py (https://github.com/NVlabs/ffhq-dataset): the official Google Drive
# files listed in the official metadata JSON. That script's own download loop no longer works with Google Drive,
# so the JSON is fetched with gdown and the thumbnails with tools/download_ffhq_thumbs.py (size + MD5 verified).
mkdir -p data/ffhq
(
  cd data/ffhq
  # The 255 MB metadata JSON triggers Google Drive's "can't scan for viruses" page; gdown handles it.
  JSON=ffhq-dataset-v2.json
  JSON_MD5=425ae20f06a4da1d4dc0f46d40ba5fd6
  if [ ! -f "$JSON" ] || ! echo "$JSON_MD5  $JSON" | md5sum -c --status -; then
    rm -f "$JSON"
    uv run gdown 16N0RV4fHI6joBuKbQAoG34V_cQk7vxSA -O "$JSON" || true   # result is checked by MD5 below
    if ! echo "$JSON_MD5  $JSON" | md5sum -c --status -; then
      echo "[download] $JSON is incomplete or wrong (MD5 mismatch). Google Drive may be rate-limiting;"
      echo "           try again later, or download it in a browser from"
      echo "           https://drive.google.com/file/d/16N0RV4fHI6joBuKbQAoG34V_cQk7vxSA and copy it to data/ffhq/."
      rm -f "$JSON"
      exit 1
    fi
  fi
  echo "[download] $JSON OK (MD5 verified)"
)

# 70,000 thumbnails. Verified files are skipped, so a rerun resumes. Exit code 2 means Google Drive kept
# refusing requests; wait and retry a few times.
for attempt in 1 2 3 4 5 6; do
  status=0
  uv run python tools/download_ffhq_thumbs.py --ffhq_dir data/ffhq || status=$?
  if [ "$status" -eq 0 ]; then break; fi
  if [ "$attempt" -eq 6 ]; then
    echo "[download] giving up for now; responses Google Drive sent are in data/ffhq/drive_errors/"
    exit 1
  fi
  echo "[download] attempt ${attempt} ended with exit code ${status}; retrying in 10 minutes (Ctrl+C to stop)"
  sleep 600
done

# ---------------------------------------------------------------- 3) verify
uv run python tools/verify_dataset.py --data_root data/ffhq/thumbnails128x128 --full
