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
# NVIDIA's official script downloads the metadata JSON (~255 MB) and then 70,000 PNGs from Google Drive.
# Files already present are skipped, so after a failure (e.g. Drive quota) just rerun to resume.
mkdir -p data/ffhq
curl -fsSL -o data/ffhq/download_ffhq.py \
  https://raw.githubusercontent.com/NVlabs/ffhq-dataset/master/download_ffhq.py
(
  cd data/ffhq
  # The 255 MB metadata JSON triggers Google Drive's "can't scan for viruses" page, which the official
  # script cannot get past (it saves the small HTML page and fails with "Incorrect file size").
  # Fetch the JSON with gdown first; the official script then skips it and downloads the thumbnails.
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

  for attempt in 1 2 3 4 5; do
    if uv run python download_ffhq.py --thumbs --num_threads 16; then break; fi
    echo "[download] failed (attempt ${attempt}) - retrying in 10 minutes (Ctrl+C to stop)"
    sleep 600
  done
)

# ---------------------------------------------------------------- 3) verify
uv run python tools/verify_dataset.py --data_root data/ffhq/thumbnails128x128
