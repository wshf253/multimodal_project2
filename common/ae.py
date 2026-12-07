"""동결된 FLUX autoencoder 래퍼와 latent 채널별 정규화.

    y (128x128x3, uint8) --E_AE--> h (16x16x16) --(h - mu_c)/sigma_c--> x  (생성 모델이 학습하는 공간)
    x_hat --denormalize--> h_hat --D_AE--> y_hat

AE는 학습/교체하지 않습니다 (requires_grad=False, eval 모드).
"""
from __future__ import annotations

from pathlib import Path

import torch
from diffusers import AutoencoderKL


def _resolve_ae_dir(path: str | Path) -> Path:
    """config.json 이 있는 폴더를 찾는다. (checkpoints/flux-vae 또는 checkpoints/flux-vae/vae 모두 허용)"""
    path = Path(path)
    for cand in (path, path / "vae"):
        if (cand / "config.json").is_file():
            return cand
    raise FileNotFoundError(f"{path} 또는 {path / 'vae'} 에 config.json 이 없습니다. scripts/download_data.sh 를 먼저 실행하세요.")


class FluxAE:
    def __init__(self, path: str | Path = "checkpoints/flux-vae", device: str | torch.device = "cuda",
                 dtype: torch.dtype = torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype
        self.vae = AutoencoderKL.from_pretrained(_resolve_ae_dir(path), torch_dtype=dtype).to(self.device).eval()
        self.vae.requires_grad_(False)
        assert self.vae.config.latent_channels == 16, "FLUX AE는 latent 채널이 16이어야 합니다."

    @classmethod
    def from_module(cls, vae: AutoencoderKL, device="cpu", dtype=torch.float32) -> "FluxAE":
        """테스트용: 이미 만들어진 AutoencoderKL 을 감싼다."""
        obj = cls.__new__(cls)
        obj.device, obj.dtype = torch.device(device), dtype
        obj.vae = vae.to(obj.device, dtype).eval()
        obj.vae.requires_grad_(False)
        return obj

    @torch.no_grad()
    def encode(self, img_uint8: torch.Tensor) -> torch.Tensor:
        """uint8 [B,3,128,128] -> h float32 [B,16,16,16]. 사후분포에서 샘플링하지 않고 평균(mode)을 사용."""
        x = img_uint8.to(self.device, self.dtype) / 127.5 - 1.0
        h = self.vae.encode(x).latent_dist.mean
        return h.float()

    @torch.no_grad()
    def decode(self, h: torch.Tensor) -> torch.Tensor:
        """h [B,16,16,16] -> uint8 [B,3,128,128]"""
        y = self.vae.decode(h.to(self.device, self.dtype)).sample.float()
        return ((y.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


class LatentNormalizer:
    """채널별 고정 통계(학습 latent에서 계산)로 정규화/역정규화."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        self.mean = mean.float().view(1, -1, 1, 1)
        self.std = std.float().view(1, -1, 1, 1)

    @classmethod
    def load(cls, path: str | Path = "cache/latents/latent_stats.pt") -> "LatentNormalizer":
        d = torch.load(path, map_location="cpu")
        return cls(d["mean"], d["std"])

    def normalize(self, h: torch.Tensor) -> torch.Tensor:
        return (h - self.mean.to(h)) / self.std.to(h)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std.to(x) + self.mean.to(x)
