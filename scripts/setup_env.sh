#!/usr/bin/env bash
# Install the locked environment with uv (RTX PRO 6000 / Blackwell = sm_120 -> CUDA 12.8 build of PyTorch, pinned in uv.lock)
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Install it with:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

uv sync --locked          # creates .venv with exactly the versions in uv.lock

uv run python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print("bf16 matmul OK:", (x @ x).float().abs().mean().item() > 0)
PY
