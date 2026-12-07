"""Assignment budget checks: parameter caps / NFE (network forward calls during sampling).

Parameter caps (frozen AE excluded, EMA copy not counted):
    vae        50M  (encoder + decoder combined)
    diffusion  80M
    flow       50M
Sampling budget: vae = one decoder pass, diffusion/flow = NFE <= 50 (AE decoder calls excluded)
"""
from __future__ import annotations

import torch
from torch import nn

PARAM_CAPS = {"vae": 50_000_000, "diffusion": 80_000_000, "flow": 50_000_000}
NFE_CAPS = {"vae": 1, "diffusion": 50, "flow": 50}


def count_params(model: nn.Module) -> int:
    """Parameter count of a trainable network (all parameters regardless of requires_grad, buffers excluded)."""
    return sum(p.numel() for p in model.parameters())


def check_param_cap(model: nn.Module, kind: str, verbose: bool = True) -> int:
    n = count_params(model)
    cap = PARAM_CAPS[kind]
    if verbose:
        print(f"[budget] {kind}: {n:,} params ({n / 1e6:.2f}M) / cap {cap / 1e6:.0f}M")
    if n > cap:
        raise ValueError(f"{kind} has {n:,} parameters, above the cap of {cap:,} (exceeding it gives zero FID credit).")
    return n


class NFECounter:
    """Count model forward calls. One call per batch = NFE 1 per image.

        with NFECounter(model, kind="flow") as c:
            x = sampler(model, noise)
        print(c.count)   # raises in __exit__ if above 50
    """

    def __init__(self, model: nn.Module, kind: str | None = None):
        self.model, self.kind, self.count = model, kind, 0
        self._handle = None

    def _hook(self, module, args):
        self.count += 1

    def __enter__(self) -> "NFECounter":
        self.count = 0
        self._handle = self.model.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._handle.remove()
        if exc_type is None and self.kind is not None and self.count > NFE_CAPS[self.kind]:
            raise ValueError(f"{self.kind} NFE {self.count} > budget {NFE_CAPS[self.kind]}")
        return False


if __name__ == "__main__":
    net = nn.Sequential(nn.Linear(10, 10), nn.ReLU(), nn.Linear(10, 10))
    check_param_cap(net, "flow")
    with NFECounter(net, "flow") as c:
        x = torch.randn(4, 10)
        for _ in range(25):           # mimic Heun with 25 steps = 50 NFE
            net(x); net(x)
    print("NFE:", c.count)
