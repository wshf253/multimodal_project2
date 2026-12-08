"""Shared generation routine: fixed-seed noise -> method.sample -> (denormalize -> AE decode) -> uint8 images.

* Every sampler (VAE / DDIM eta=0 / DPM-Solver++ / ODE) is deterministic given its initial noise.
  All initial noise is drawn at once from a single seed, so changing the batch size gives the same images.
* NFE is measured per batch with NFECounter (actual forward calls); exceeding the budget raises an error.
"""
from __future__ import annotations

import torch

from .budget import NFECounter


def make_noise(shape: tuple, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn((n, *shape), generator=g)


@torch.no_grad()
def generate_latents(method, model, n: int, seed: int, batch_size: int = 1000, device="cuda", amp: bool = True,
                     data_shape=(16, 16, 16), noise: torch.Tensor | None = None):
    """Return latents x̂ [n,16,16,16] in normalized space (CPU, float32) and NFE per image"""
    model.eval()
    shape = method.noise_shape(model) or data_shape
    if noise is None:
        noise = make_noise(shape, n, seed)
    outs, nfe = [], None
    for s in range(0, n, batch_size):
        z = noise[s:s + batch_size].to(device)
        with NFECounter(method.nfe_module(model), kind=method.kind) as c:
            x = method.sample(model, z, amp=amp)
        nfe = c.count if nfe is None else max(nfe, c.count)
        outs.append(x.float().cpu())
    return torch.cat(outs), nfe


@torch.no_grad()
def decode_to_uint8(ae, normalizer, x: torch.Tensor, batch_size: int = 100) -> torch.Tensor:
    """Normalized latents -> denormalize -> FLUX AE decode -> uint8 [n,3,128,128] (CPU)

    The AE decoder's activations at 128x128 dominate peak GPU memory (it grows linearly with batch_size),
    so keep this small when several runs share one GPU; throughput barely changes."""
    outs = []
    for s in range(0, len(x), batch_size):
        h = normalizer.denormalize(x[s:s + batch_size].to(ae.device))
        outs.append(ae.decode(h).cpu())
    return torch.cat(outs)
