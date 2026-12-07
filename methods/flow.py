"""Flow matching (rectified flow) training + Euler / Heun ODE sampling.

    x_t = (1 - t) x0 + t ε,   t ∈ [0,1],   target velocity v = ε - x0
    generation: integrate dx/dt = v_θ(x, t) from t=1 (noise) to t=0 (data)
    t distribution: 'uniform' | 'logit_normal' (SD3, Esser et al. 2024)
    time-grid shift s: t' = s·t / (1 + (s-1)·t)   (s>1 puts more steps near the noise end, t≈1)
"""
from __future__ import annotations

import torch

from .base import Method, autocast


class FlowMethod(Method):
    kind = "flow"

    def __init__(self, t_dist: str = "logit_normal", ln_mean: float = 0.0, ln_std: float = 1.0,
                 sampler: str = "heun", steps: int = 25, time_shift: float = 1.0):
        assert t_dist in ("uniform", "logit_normal") and sampler in ("euler", "heun")
        self.t_dist, self.ln_mean, self.ln_std = t_dist, ln_mean, ln_std
        self.sampler, self.steps, self.time_shift = sampler, steps, time_shift

    @property
    def nfe(self):
        return self.steps * (2 if self.sampler == "heun" else 1)

    def sample_t(self, b, device):
        if self.t_dist == "uniform":
            return torch.rand(b, device=device)
        return torch.sigmoid(self.ln_mean + self.ln_std * torch.randn(b, device=device))

    def loss(self, model, x0, step: int):
        b = x0.shape[0]
        t = self.sample_t(b, x0.device)
        eps = torch.randn_like(x0)
        tt = t.view(b, 1, 1, 1)
        xt = (1 - tt) * x0 + tt * eps
        v = model(xt, t).float()
        mse = (v - (eps - x0)).pow(2).mean(dim=(1, 2, 3))
        return mse.mean(), {"mse": mse.mean().detach()}

    def time_grid(self, device):
        t = torch.linspace(1.0, 0.0, self.steps + 1, device=device, dtype=torch.float64)
        s = self.time_shift
        if s != 1.0:
            t = s * t / (1 + (s - 1) * t)
        return t.float()

    def noise_shape(self, model):
        return None

    def nfe_module(self, model):
        return model

    def _v(self, model, x, t, amp):
        tt = torch.full((x.shape[0],), float(t), device=x.device)
        with autocast(amp and x.is_cuda):
            return model(x, tt).float()

    @torch.no_grad()
    def sample(self, model, noise, amp: bool = True):
        ts = self.time_grid(noise.device)
        x = noise
        for i in range(self.steps):
            t, tn = ts[i], ts[i + 1]
            dt = tn - t                                   # negative (1 -> 0)
            v = self._v(model, x, t, amp)
            if self.sampler == "euler":
                x = x + dt * v
            else:                                         # Heun (second order): 2 NFE per step
                xe = x + dt * v
                v2 = self._v(model, xe, tn, amp)
                x = x + dt * 0.5 * (v + v2)
        return x

    def describe(self):
        return {"method": "flow", "path": "x_t=(1-t)x0+t*eps", "target": "v=eps-x0", "t_dist": self.t_dist,
                "ln_mean": self.ln_mean, "ln_std": self.ln_std, "sampler": self.sampler, "steps": self.steps,
                "time_shift": self.time_shift, "nfe": self.nfe}
