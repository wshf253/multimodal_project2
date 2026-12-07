from __future__ import annotations

import contextlib

import torch


def autocast(enabled: bool, device_type: str = "cuda"):
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16)


class Method:
    """학습 목표(loss)와 생성 절차(sample)를 묶은 인터페이스.

    loss(model, x0, step)        -> (스칼라 loss, 로그 dict)
    sample(model, noise, amp)    -> 생성 latent x̂ (정규화 공간)
    noise_shape(model)           -> 생성 시작 노이즈 모양 (배치 제외)
    nfe_module(model)            -> NFE 를 세는 대상 모듈
    nfe                          -> 이미지당 네트워크 forward 횟수
    """
    kind: str = ""

    def describe(self) -> dict:
        raise NotImplementedError
