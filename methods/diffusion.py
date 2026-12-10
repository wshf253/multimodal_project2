"""Discrete-time DDPM training + DDIM / DPM-Solver++(2M, 3M) sampling.

    x_t = sqrt(ᾱ_t) x0 + sqrt(1-ᾱ_t) ε,   t ∈ {0..T-1}
    prediction: 'eps' (assignment's base formula) | 'v' (v = sqrt(ᾱ)ε - sqrt(1-ᾱ)x0) | 'x0'
    loss_weighting: 'none' | 'min_snr' (Hang et al. 2023, γ=5)
    spacing (sampling timesteps): 'trailing' (uniform in t, starts at T-1) | 'logsnr' (uniform in λ = log(α/σ),
        the DPM-Solver default) | 'karras' (σ^(1/ρ) uniform, ρ=7, Karras et al. 2022); the last two run from
        t_max (default T-1) down to t_min and are rounded to the trained integer timesteps (duplicates dropped, so NFE ≤ steps)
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
                 sampler: str = "ddim", steps: int = 50, spacing: str = "trailing", t_min: int = 0, t_max: int = -1):
        assert prediction in ("eps", "v", "x0") and sampler in ("ddim", "dpmpp_2m", "dpmpp_3m")
        assert spacing in ("trailing", "logsnr", "karras")
        self.T, self.schedule, self.prediction = T, schedule, prediction
        self.loss_weighting, self.gamma = loss_weighting, min_snr_gamma
        self.sampler, self.steps, self.spacing, self.t_min = sampler, steps, spacing, int(t_min)
        self.t_max = T - 1 if int(t_max) < 0 else int(t_max)
        self.ac64 = make_alphas_cumprod(schedule, T)              # float64, CPU
        self._ac = {}

    @property
    def nfe(self):
        return len(self.timesteps())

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
        """Descending integer timesteps, one model call each.
        'trailing': starts at T-1 (e.g. 50 steps -> 999, 979, ..., 19)."""
        if self.spacing == "trailing":
            return (np.round(np.arange(self.T, 0, -self.T / self.steps)) - 1).astype(np.int64)
        ab = self.ac64.numpy()
        lam = 0.5 * np.log(ab / (1 - ab))                                   # decreasing in t
        lo, hi = lam[self.t_max], lam[self.t_min]
        if self.spacing == "logsnr":
            targets = np.linspace(lo, hi, self.steps)
        else:                                                               # karras: σ = exp(-λ), ρ = 7
            rho = 7.0
            s_max, s_min = np.exp(-lo) ** (1 / rho), np.exp(-hi) ** (1 / rho)
            targets = -rho * np.log(np.linspace(s_max, s_min, self.steps))
        ts = np.array([int(np.argmin(np.abs(lam - v))) for v in targets], dtype=np.int64)
        _, first = np.unique(ts, return_index=True)
        return ts[np.sort(first)]                                           # keeps the descending order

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
        """DDIM (η=0) == DPM-Solver++(1). Multistep DPM-Solver++ (Lu et al. 2022) in data (x0) prediction:
        the order ramps up over the first steps, and the last step to ᾱ=1 (clean data) is first order."""
        ts = self.timesteps()
        ac = self.ac(noise.device)
        lam = lambda ab: 0.5 * torch.log(ab / (1 - ab))                   # λ = log(α/σ)
        max_order = {"ddim": 1, "dpmpp_2m": 2, "dpmpp_3m": 3}[self.sampler]
        x = noise
        hist_x0, hist_lam = [], []                                        # newest last
        for i, t in enumerate(ts):
            x0, eps = self._pred_x0_eps(model, x, int(t), amp)
            ab_s = ac[t]
            last = i + 1 == len(ts)
            ab_t = torch.tensor(1.0, device=x.device) if last else ac[ts[i + 1]]
            hist_x0, hist_lam = (hist_x0 + [x0])[-3:], (hist_lam + [lam(ab_s)])[-3:]
            order = 1 if last else min(max_order, len(hist_x0))
            if order == 1:
                x = ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps
                continue
            h = lam(ab_t) - hist_lam[-1]
            a_t, ratio = ab_t.sqrt(), ((1 - ab_t) / (1 - ab_s)).sqrt()
            m0, m1 = hist_x0[-1], hist_x0[-2]
            r0 = (hist_lam[-1] - hist_lam[-2]) / h
            d1_0 = (m0 - m1) / r0
            if order == 2:
                x = ratio * x - a_t * torch.expm1(-h) * (m0 + 0.5 * d1_0)
            else:
                m2 = hist_x0[-3]
                r1 = (hist_lam[-2] - hist_lam[-3]) / h
                d1_1 = (m1 - m2) / r1
                d1 = d1_0 + r0 / (r0 + r1) * (d1_0 - d1_1)
                d2 = (d1_0 - d1_1) / (r0 + r1)
                x = (ratio * x - a_t * torch.expm1(-h) * m0 + a_t * (torch.expm1(-h) / h + 1) * d1
                     - a_t * ((torch.expm1(-h) + h) / h ** 2 - 0.5) * d2)
        return x

    def describe(self):
        return {"method": "diffusion", "T": self.T, "schedule": self.schedule, "prediction": self.prediction,
                "loss_weighting": self.loss_weighting, "min_snr_gamma": self.gamma,
                "sampler": self.sampler, "eta": 0.0, "steps": self.steps, "timestep_spacing": self.spacing,
                "t_range": [self.t_max, self.t_min] if self.spacing != "trailing" else None,
                "nfe": self.nfe}
