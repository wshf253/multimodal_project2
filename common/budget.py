"""과제 예산 검증: 파라미터 상한 / NFE(샘플링 시 네트워크 forward 횟수).

파라미터 상한 (frozen AE 제외, EMA 사본은 세지 않음):
    vae        50M  (encoder + decoder 합산)
    diffusion  80M
    flow       50M
생성 예산: vae = decoder 1회, diffusion/flow = NFE 50 이하 (AE decoder 호출은 제외)
"""
from __future__ import annotations

import torch
from torch import nn

PARAM_CAPS = {"vae": 50_000_000, "diffusion": 80_000_000, "flow": 50_000_000}
NFE_CAPS = {"vae": 1, "diffusion": 50, "flow": 50}


def count_params(model: nn.Module) -> int:
    """학습 대상 네트워크의 파라미터 수 (requires_grad 여부와 무관하게 모두 셈, 버퍼 제외)."""
    return sum(p.numel() for p in model.parameters())


def check_param_cap(model: nn.Module, kind: str, verbose: bool = True) -> int:
    n = count_params(model)
    cap = PARAM_CAPS[kind]
    if verbose:
        print(f"[budget] {kind}: {n:,} params ({n / 1e6:.2f}M) / cap {cap / 1e6:.0f}M")
    if n > cap:
        raise ValueError(f"{kind} 파라미터 {n:,} 가 상한 {cap:,} 를 초과합니다 (초과 시 FID 0점).")
    return n


class NFECounter:
    """모델 forward 호출 횟수를 센다. 배치 단위로 한 번 호출 = 이미지당 NFE 1.

        with NFECounter(model, kind="flow") as c:
            x = sampler(model, noise)
        print(c.count)   # 50 이하가 아니면 __exit__ 에서 에러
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
            raise ValueError(f"{self.kind} NFE {self.count} > 예산 {NFE_CAPS[self.kind]}")
        return False


if __name__ == "__main__":
    net = nn.Sequential(nn.Linear(10, 10), nn.ReLU(), nn.Linear(10, 10))
    check_param_cap(net, "flow")
    with NFECounter(net, "flow") as c:
        x = torch.randn(4, 10)
        for _ in range(25):           # Heun 25 step = 50 NFE 흉내
            net(x); net(x)
    print("NFE:", c.count)
