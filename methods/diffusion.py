"""Discrete-time DDPM training + DDIM / DPM-Solver++(2M) sampling.

    x_t = sqrt(ᾱ_t) x0 + sqrt(1-ᾱ_t) ε,   t ∈ {0..T-1}
    prediction: 'eps' (assignment's base formula) | 'v' (v = sqrt(ᾱ)ε - sqrt(1-ᾱ)x0) | 'x0'
    loss_weighting: 'none' | 'min_snr' (Hang et al. 2023, γ=5)
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .base import Method, autocast


def make_alphas_cumprod(schedule: str, T: int) -> torch.Tensor:
    if schedule == "linear":                       # DDPM (Ho et al.)
        betas = np.linspace(1e-4, 0.02, T, dtype=np.float64)
    elif schedule == "scaled_linear":              # Stable Diffusion family
        betas = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, T, dtype=np.float64) ** 2
    elif schedule == "cosine":                     # Nichol & Dhariwal 2021
        s = 0.008
        f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
        betas = np.array([min(1 - f(i + 1) / f(i), 0.999) for i in range(T)], dtype=np.float64)
    else:
        raise ValueError(schedule)
    return torch.from_numpy(np.cumprod(1.0 - betas))


class DiffusionMethod(Method):
    kind = "diffusion"

    def __init__(self, T: int = 1000, schedule: str = "cosine", prediction: str = "v",
                 loss_weighting: str = "min_snr", min_snr_gamma: float = 5.0,
                 sampler: str = "ddim", steps: int = 50):
        assert prediction in ("eps", "v", "x0") and sampler in ("ddim", "dpmpp_2m")
        self.T, self.schedule, self.prediction = T, schedule, prediction
        self.loss_weighting, self.gamma = loss_weighting, min_snr_gamma
        self.sampler, self.steps = sampler, steps
        self.ac64 = make_alphas_cumprod(schedule, T)              # float64, CPU
        self._ac = {}

    @property
    def nfe(self):
        return self.steps

    def ac(self, device):
        if device not in self._ac:
            self._ac[device] = self.ac64.float().to(device)
        return self._ac[device]

    # ------------------------------------------------------------------ training
    def loss(self, model, x0, step: int):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        eps = torch.randn_like(x0)
        ab = self.ac(x0.device)[t].view(b, 1, 1, 1)
        a, s = ab.sqrt(), (1 - ab).sqrt()
        xt = a * x0 + s * eps
        out = model(xt, t.float()).float()
        target = {"eps": eps, "v": a * eps - s * x0, "x0": x0}[self.prediction]
        mse = (out - target).pow(2).mean(dim=(1, 2, 3))                               # [B]
        snr = (ab / (1 - ab)).view(b)
        if self.loss_weighting == "min_snr":
            clipped = snr.clamp(max=self.gamma)
            w = {"eps": clipped / snr, "v": clipped / (snr + 1), "x0": clipped}[self.prediction]
        elif self.loss_weighting == "none":
            w = torch.ones_like(snr)
        else:
            raise ValueError(self.loss_weighting)
        loss = (w * mse).mean()
        return loss, {"mse": mse.mean().detach()}

    # ------------------------------------------------------------------ sampling
    def timesteps(self):
        """'trailing' spacing: starts at T-1 (e.g. 50 steps -> 999, 979, ..., 19)"""
        return (np.round(np.arange(self.T, 0, -self.T / self.steps)) - 1).astype(np.int64)

    def _pred_x0_eps(self, model, x, t: int, amp: bool):
        ab = self.ac(x.device)[t]
        a, s = ab.sqrt(), (1 - ab).sqrt()
        tt = torch.full((x.shape[0],), float(t), device=x.device)
        with autocast(amp and x.is_cuda):
            out = model(x, tt).float()
        if self.prediction == "eps":
            eps = out; x0 = (x - s * eps) / a
        elif self.prediction == "v":
            x0 = a * x - s * out; eps = s * x + a * out
        else:
            x0 = out; eps = (x - a * x0) / s
        return x0, eps

    def noise_shape(self, model):
        return None                                   # same shape as the data [16,16,16]

    def nfe_module(self, model):
        return model

    @torch.no_grad()
    def sample(self, model, noise, amp: bool = True):
        ts = self.timesteps()
        ac = self.ac(noise.device)
        x = noise
        x0_prev, h_prev = None, None
        for i, t in enumerate(ts):
            x0, eps = self._pred_x0_eps(model, x, int(t), amp)
            ab_s = ac[t]
            ab_t = ac[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
            last = i + 1 == len(ts)
            if self.sampler == "ddim" or i == 0 or last:
                # DDIM (eta=0) == first-order DPM-Solver++; the last step goes to ᾱ=1 (clean data)
                x = ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps
            else:
                lam = lambda ab: 0.5 * torch.log(ab / (1 - ab))       # λ = log(α/σ)
                h = lam(ab_t) - lam(ab_s)
                r = h_prev / h
                d = (1 + 1 / (2 * r)) * x0 - (1 / (2 * r)) * x0_prev
                x = ((1 - ab_t) / (1 - ab_s)).sqrt() * x - ab_t.sqrt() * torch.expm1(-h) * d
            if not last:
                lam_s = 0.5 * torch.log(ab_s / (1 - ab_s))
                lam_t = 0.5 * torch.log(ab_t / (1 - ab_t))
                h_prev = lam_t - lam_s
            x0_prev = x0
        return x

    def describe(self):
        return {"method": "diffusion", "T": self.T, "schedule": self.schedule, "prediction": self.prediction,
                "loss_weighting": self.loss_weighting, "min_snr_gamma": self.gamma,
                "sampler": self.sampler, "eta": 0.0, "steps": self.steps, "timestep_spacing": "trailing",
                "nfe": self.nfe}
