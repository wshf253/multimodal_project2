"""생성 공통 루틴: 고정 seed 노이즈 -> method.sample -> (역정규화 -> AE 디코딩) -> uint8 이미지.

* 모든 샘플러(VAE / DDIM η=0 / DPM-Solver++ / ODE)는 초기 노이즈가 정해지면 결정적입니다.
  초기 노이즈를 seed 하나로 한 번에 만들기 때문에, 배치 크기를 바꿔도 같은 이미지가 나옵니다.
* NFE 는 배치마다 NFECounter 로 실제 forward 횟수를 세어 예산 초과 시 에러를 냅니다.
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
    """정규화 공간의 latent x̂ [n,16,16,16] (CPU, float32) 와 이미지당 NFE 반환"""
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
def decode_to_uint8(ae, normalizer, x: torch.Tensor, batch_size: int = 500) -> torch.Tensor:
    """정규화 latent -> 역정규화 -> FLUX AE 디코딩 -> uint8 [n,3,128,128] (CPU)"""
    outs = []
    for s in range(0, len(x), batch_size):
        h = normalizer.denormalize(x[s:s + batch_size].to(ae.device))
        outs.append(ae.decode(h).cpu())
    return torch.cat(outs)
