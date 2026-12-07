"""β-VAE objective:  L = E_q[ ||x - D(z)||² ] + β · KL(q(z|x) || N(0,I))   (summed over dims, averaged over batch)

KL warm-up: β_t = β · min(1, step / kl_warmup_steps)
"""
from __future__ import annotations

import torch

from .base import Method, autocast


class VAEMethod(Method):
    kind = "vae"

    def __init__(self, beta: float = 1.0, kl_warmup_steps: int = 10_000):
        self.beta, self.kl_warmup_steps = beta, kl_warmup_steps
        self.nfe = 1

    def beta_at(self, step: int) -> float:
        if self.kl_warmup_steps <= 0:
            return self.beta
        return self.beta * min(1.0, step / self.kl_warmup_steps)

    def loss(self, model, x0, step: int):
        recon, mu, logvar = model(x0)
        recon, mu, logvar = recon.float(), mu.float(), logvar.float()
        rec = (recon - x0).pow(2).flatten(1).sum(1)                                   # [B]
        kl_el = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)                       # [B, z...]
        kl = kl_el.flatten(1).sum(1)                                                  # [B]
        beta_t = self.beta_at(step)
        loss = (rec + beta_t * kl).mean()
        # active units: number of latent dims whose mean varies with the data (posterior-collapse diagnostic, Burda et al.)
        active = (mu.flatten(1).var(0) > 1e-2).sum()
        return loss, {"recon_sum": rec.mean().detach(), "recon_mse": (rec.mean() / x0[0].numel()).detach(),
                      "kl": kl.mean().detach(), "beta": torch.tensor(beta_t), "active_units": active.detach()}

    def noise_shape(self, model):
        return tuple(model.z_shape)

    def nfe_module(self, model):
        return model.decoder

    @torch.no_grad()
    def sample(self, model, noise, amp: bool = True):
        with autocast(amp and noise.is_cuda):
            return model.decode(noise).float()                                         # z ~ N(0,I) -> D(z), one pass

    def describe(self):
        return {"method": "vae", "beta": self.beta, "kl_warmup_steps": self.kl_warmup_steps,
                "sampler": "z~N(0,I) -> decoder (1 pass)", "nfe": self.nfe}
