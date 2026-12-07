from __future__ import annotations

import contextlib

import torch


def autocast(enabled: bool, device_type: str = "cuda"):
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16)


class Method:
    """Interface bundling a training objective (loss) and a generation procedure (sample).

    loss(model, x0, step)        -> (scalar loss, log dict)
    sample(model, noise, amp)    -> generated latents x̂ (normalized space)
    noise_shape(model)           -> shape of the starting noise (without batch)
    nfe_module(model)            -> module whose forward calls are counted as NFE
    nfe                          -> network forward calls per image
    """
    kind: str = ""

    def describe(self) -> dict:
        raise NotImplementedError
