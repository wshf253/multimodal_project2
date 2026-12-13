"""Load a training checkpoint for sampling (EMA weights), shared by sample.py and the report tools."""
from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

import torch

from .ae import FluxAE, LatentNormalizer
from .budget import check_param_cap
from .config import apply_overrides


@dataclass
class Sampler:
    kind: str            # vae | diffusion | flow
    step: int            # training step of the checkpoint
    cfg: dict
    model: torch.nn.Module
    method: object
    normalizer: LatentNormalizer
    n_params: int
    device: torch.device
    amp: bool
    _ae: FluxAE | None = None

    @property
    def ae(self) -> FluxAE:
        if self._ae is None:
            self._ae = FluxAE(self.cfg["ae"], device=self.device)
        return self._ae

    def noise_shape(self, data_shape=(16, 16, 16)) -> tuple:
        return self.method.noise_shape(self.model) or data_shape


def stats_path(cfg: dict, ckpt: str) -> Path:
    """Latent normalization statistics: the path in the config (cache/latents/latent_stats.pt after data
    preparation), else a latent_stats.pt next to the checkpoint (as in the submitted checkpoint zip)."""
    p = Path(cfg["data"]["stats"])
    if p.exists():
        return p
    q = Path(ckpt).parent / "latent_stats.pt"
    if q.exists():
        return q
    raise FileNotFoundError(f"latent statistics not found: {p} (run tools/prepare_latents.py) or {q}")


def load_sampler(ckpt: str, sets: list[str] | None = None, device: str | None = None, amp: bool = True) -> Sampler:
    """ckpt (best.pt / latest.pt / ema_*.pt) -> EMA model + method; `sets` overrides config keys (method.* for samplers)."""
    from methods import build_method
    from models import build_model

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = apply_overrides(ck["cfg"], sets or [])
    kind = ck["kind"]
    model = build_model(cfg["model"])
    model.load_state_dict(ck["ema"])
    model = model.to(dev).eval()
    n_params = check_param_cap(model, kind)
    return Sampler(kind=kind, step=ck["step"], cfg=cfg, model=model, method=build_method(kind, cfg["method"]),
                   normalizer=LatentNormalizer.load(stats_path(cfg, ckpt)), n_params=n_params, device=dev,
                   amp=amp and dev.type == "cuda")
