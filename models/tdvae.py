"""Model 1 (final): top-down hierarchical latent VAE (Ladder VAE / NVAE / VDVAE family), noise-parameterized.

Structure
    bottom-up encoder   x (16x16x16) -> ResNet features f16, f8, f4
    top-down decoder    learned 4x4 state h -> latent blocks at 4x4, then 8x8, then 16x16 (upsampling between)
    latent block l      prior     z_l = mu_p(h) + sigma_p(h) * eps_l          (conditional prior p(z_l | z_<l))
                        posterior q(eps_l | x, eps_<l) = N(m_l, v_l) from [h, f_r]   (training only)
                        posterior="x_only": N(m_l, v_l) from f_r alone, so q(eps | x) is ONE diagonal
                        Gaussian whose means / log-variances are computed from x only (no sampled eps_<l)
                        h <- ResBlock(h + W z_l)

The latent code is eps = (eps_1, ..., eps_L), so the assignment's formulation holds exactly:
    prior          eps ~ N(0, I)
    loss           ||x - D(eps)||^2 + beta * KL(q(eps | x) || N(0, I))     (KL summed over all blocks)
    generation     eps ~ N(0, I) -> D(eps): one top-down pass of the decoder (NFE 1)
KL(q(eps_l|.) || N(0,I)) equals the usual hierarchical-VAE term KL(q(z_l|x,z_<l) || p(z_l|z_<l)), because both
distributions go through the same affine map z = mu_p + sigma_p * eps. Unlike independent per-level priors
(models/hvae.py), each finer latent is generated in the context of the coarser ones, which removes the prior hole
that made the independent version's samples much worse than its reconstructions.
"""
from __future__ import annotations

import torch
from torch import nn

from .layers import AttnBlock, Downsample, ResBlock, Upsample, norm, zero_module


def _head(in_ch: int, out_ch: int, mid: int) -> nn.Sequential:
    """Light bottleneck head (1x1 -> 3x3 -> 1x1) predicting Gaussian parameters; zero-initialized output."""
    return nn.Sequential(norm(in_ch), nn.SiLU(), nn.Conv2d(in_ch, mid, 1), norm(mid), nn.SiLU(),
                         nn.Conv2d(mid, mid, 3, padding=1), norm(mid), nn.SiLU(), zero_module(nn.Conv2d(mid, out_ch, 1)))


class LatentBlock(nn.Module):
    def __init__(self, ch: int, feat_ch: int, z_ch: int, dropout: float, posterior: str = "topdown"):
        super().__init__()
        assert posterior in ("topdown", "x_only"), posterior
        self.x_only = posterior == "x_only"
        mid = max(32, ch // 4 // 32 * 32)                      # multiple of 32 (GroupNorm)
        self.prior = _head(ch, 2 * z_ch, mid)                   # zero init -> prior starts as N(0, I) in z
        # zero init -> posterior starts as N(0, I) in eps; x_only: from encoder features of x alone
        self.post = _head(feat_ch if self.x_only else ch + feat_ch, 2 * z_ch, mid)
        self.z_proj = nn.Conv2d(z_ch, ch, 1)
        self.res = ResBlock(ch, ch, dropout=dropout)

    def forward(self, h, eps=None, feat=None, sample=True):
        mu_p, log_sp = self.prior(h).float().chunk(2, dim=1)
        log_sp = log_sp.clamp(-7.0, 3.0)
        post = None
        if feat is not None:                                    # training / encoding: posterior over eps
            m, logv = self.post(feat if self.x_only else torch.cat([h, feat], 1)).float().chunk(2, dim=1)
            logv = logv.clamp(-30.0, 20.0)
            eps = m + torch.exp(0.5 * logv) * torch.randn_like(m) if sample else m
            post = (m, logv)
        z = mu_p + torch.exp(log_sp) * eps.float()
        h = self.res(h + self.z_proj(z.to(h.dtype)))
        return h, post


class TopDownDecoder(nn.Module):
    """One module, so one generation = one forward call = one NFE."""

    def __init__(self, in_ch, chs, ress, feat_chs, latent_blocks, attn_resolutions, dropout, head_dim,
                 posterior="topdown"):
        super().__init__()
        top = len(ress) - 1
        self.ress, self.top = ress, top
        self.h0 = nn.Parameter(torch.zeros(1, chs[top], ress[top], ress[top]))
        nblocks = {int(r): (int(n), int(c)) for r, n, c in latent_blocks}
        self.eps_shapes = []
        self.stages = nn.ModuleList()
        for i in reversed(range(len(ress))):
            r, ch = ress[i], chs[i]
            n, zc = nblocks.get(r, (0, 0))
            stage = nn.ModuleDict({
                "blocks": nn.ModuleList([LatentBlock(ch, feat_chs[i], zc, dropout, posterior) for _ in range(n)]),
                "extra": ResBlock(ch, ch, dropout=dropout) if n == 0 else nn.Identity(),
                "attn": AttnBlock(ch, head_dim) if r in attn_resolutions else nn.Identity(),
                "up": Upsample(ch, chs[i - 1]) if i > 0 else nn.Identity(),
            })
            self.stages.append(stage)
            self.eps_shapes += [(zc, r, r)] * n
        self.out = nn.Sequential(norm(chs[0]), nn.SiLU(), nn.Conv2d(chs[0], in_ch, 3, padding=1))

    def split(self, eps_flat):
        out, s = [], 0
        for c, r, _ in self.eps_shapes:
            n = c * r * r
            out.append(eps_flat[:, s:s + n].reshape(-1, c, r, r))
            s += n
        return out

    def forward(self, eps_flat=None, feats=None, sample=True):
        """Generation: eps_flat -> x_hat.  Training: feats (bottom-up features) -> (x_hat, m, logv) with flat m/logv."""
        b = eps_flat.shape[0] if eps_flat is not None else next(iter(feats.values())).shape[0]
        eps = self.split(eps_flat) if eps_flat is not None else None
        h = self.h0.expand(b, -1, -1, -1)
        ms, logvs, k = [], [], 0
        for j, stage in enumerate(self.stages):
            r = self.ress[self.top - j]
            for blk in stage["blocks"]:
                h, post = blk(h, eps=None if eps is None else eps[k], feat=None if feats is None else feats[r],
                              sample=sample)
                if post is not None:
                    ms.append(post[0].flatten(1)); logvs.append(post[1].flatten(1))
                k += 1
            h = stage["up"](stage["attn"](stage["extra"](h)))
        x = self.out(h)
        if feats is None:
            return x
        return x, torch.cat(ms, 1), torch.cat(logvs, 1)


class TopDownLatentVAE(nn.Module):
    def __init__(self, in_ch: int = 16, in_res: int = 16, ch: int = 128, ch_mult=(1, 2, 3), num_res_blocks: int = 2,
                 attn_resolutions=(8, 4), latent_blocks=((4, 4, 16), (8, 4, 8), (16, 2, 4)), dropout: float = 0.0,
                 head_dim: int = 64, posterior: str = "topdown"):
        """latent_blocks: [resolution, number of latent blocks, latent channels per block]
        posterior: 'topdown' (q(eps_l | x, eps_<l), ladder/VDVAE) | 'x_only' (one diagonal Gaussian q(eps | x))"""
        super().__init__()
        chs = [ch * m for m in ch_mult]
        ress = [in_res >> i for i in range(len(chs))]           # e.g. [16, 8, 4]
        for r, _, _ in latent_blocks:
            assert int(r) in ress, f"latent resolution {r} not in {ress}"

        # bottom-up encoder: features at every resolution
        self.conv_in = nn.Conv2d(in_ch, chs[0], 3, padding=1)
        self.enc = nn.ModuleList()
        cur = chs[0]
        for i, c in enumerate(chs):
            blocks = []
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(cur, c, dropout=dropout)); cur = c
                if ress[i] in attn_resolutions:
                    blocks.append(AttnBlock(cur, head_dim))
            self.enc.append(nn.ModuleDict({"blocks": nn.Sequential(*blocks),
                                           "down": Downsample(cur, chs[i + 1]) if i + 1 < len(chs) else nn.Identity()}))
            cur = chs[i + 1] if i + 1 < len(chs) else cur
        self.ress = ress
        self.decoder = TopDownDecoder(in_ch, chs, ress, chs, latent_blocks, attn_resolutions, dropout, head_dim,
                                      posterior)
        self.z_shape = (sum(c * r * r for c, r, _ in self.decoder.eps_shapes),)

    def features(self, x) -> dict[int, torch.Tensor]:
        h, feats = self.conv_in(x), {}
        for i, lvl in enumerate(self.enc):
            h = lvl["blocks"](h)
            feats[self.ress[i]] = h
            h = lvl["down"](h)
        return feats

    def encode(self, x):
        """Posterior means / log-variances of eps ('topdown': each level conditioned on the means of the coarser ones)."""
        _, m, logv = self.decoder(feats=self.features(x), sample=False)
        return m, logv

    def decode(self, eps):
        return self.decoder(eps)

    def forward(self, x):
        return self.decoder(feats=self.features(x), sample=True)   # (x_hat, m, logv)
