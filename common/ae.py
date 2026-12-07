"""Wrapper for the frozen FLUX autoencoder and per-channel latent normalization.

    y (128x128x3, uint8) --E_AE--> h (16x16x16) --(h - mu_c)/sigma_c--> x  (space the generative models learn)
    x_hat --denormalize--> h_hat --D_AE--> y_hat

The AE is never trained or replaced (requires_grad=False, eval mode).
"""
from __future__ import annotations

from pathlib import Path

import torch
from diffusers import AutoencoderKL


def _resolve_ae_dir(path: str | Path) -> Path:
    """Find the folder holding config.json (accepts checkpoints/flux-vae or checkpoints/flux-vae/vae)."""
    path = Path(path)
    for cand in (path, path / "vae"):
        if (cand / "config.json").is_file():
            return cand
    raise FileNotFoundError(f"No config.json in {path} or {path / 'vae'}. Run scripts/download_data.sh first.")


class FluxAE:
    def __init__(self, path: str | Path = "checkpoints/flux-vae", device: str | torch.device = "cuda",
                 dtype: torch.dtype = torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype
        self.vae = AutoencoderKL.from_pretrained(_resolve_ae_dir(path), torch_dtype=dtype).to(self.device).eval()
        self.vae.requires_grad_(False)
        assert self.vae.config.latent_channels == 16, "The FLUX AE must have 16 latent channels."

    @classmethod
    def from_module(cls, vae: AutoencoderKL, device="cpu", dtype=torch.float32) -> "FluxAE":
        """For tests: wrap an existing AutoencoderKL."""
        obj = cls.__new__(cls)
        obj.device, obj.dtype = torch.device(device), dtype
        obj.vae = vae.to(obj.device, dtype).eval()
        obj.vae.requires_grad_(False)
        return obj

    @torch.no_grad()
    def encode(self, img_uint8: torch.Tensor) -> torch.Tensor:
        """uint8 [B,3,128,128] -> h float32 [B,16,16,16]. Uses the posterior mean (mode), no sampling."""
        x = img_uint8.to(self.device, self.dtype) / 127.5 - 1.0
        h = self.vae.encode(x).latent_dist.mean
        return h.float()

    @torch.no_grad()
    def decode(self, h: torch.Tensor) -> torch.Tensor:
        """h [B,16,16,16] -> uint8 [B,3,128,128]"""
        y = self.vae.decode(h.to(self.device, self.dtype)).sample.float()
        return ((y.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


class LatentNormalizer:
    """Normalize/denormalize with fixed per-channel statistics (computed from training latents)."""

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
