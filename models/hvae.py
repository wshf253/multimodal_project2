"""Model 1 (variant): hierarchical latent VAE — latents at several resolutions, all with an N(0, I) prior.

    encoder q_phi(z|x): x (16x16x16) -> ResNet down path; a Gaussian head at each latent resolution
                        (e.g. z4: 32x4x4 for global structure, z8: 16x8x8 for detail), all from one bottom-up pass
    decoder D_theta(z): starts from the coarsest latent and adds each finer latent where its resolution is reached
    loss:               the same β-VAE objective, KL(q(z|x) || N(0, I)) summed over all levels
    generation:         every level z_l ~ N(0, I) independently -> D_theta(z)   (one decoder pass, NFE 1)

All levels are flattened into one vector (coarse first), so the training method, samplers, NFE counter and report
tools treat it exactly like the single-level LatentVAE: z_shape is (total_dims,).
"""
from __future__ import annotations

import torch
from torch import nn

from .layers import AttnBlock, Downsample, ResBlock, Upsample, norm


class _Decoder(nn.Module):
    """One module (so one forward call = one NFE): list of per-level latents (coarse -> fine) -> x_hat."""

    def __init__(self, in_ch, chs, ress, z_levels, num_res_blocks, attn_resolutions, dropout, head_dim):
        super().__init__()
        self.ress = ress
        top = len(chs) - 1
        assert ress[top] == z_levels[0][0], "the coarsest resolution must carry a latent"
        cur = chs[top]
        self.z_in = nn.ModuleDict({str(r): nn.Conv2d(c, chs[ress.index(r)] if r == ress[top] else
                                                     chs[ress.index(r) + 1], 3, padding=1) for r, c in z_levels})
        self.mid = nn.Sequential(ResBlock(cur, cur, dropout=dropout), AttnBlock(cur, head_dim),
                                 ResBlock(cur, cur, dropout=dropout))
        self.levels = nn.ModuleList()
        for i in reversed(range(len(chs))):
            blocks = []
            for _ in range(num_res_blocks + 1):
                blocks.append(ResBlock(cur, chs[i], dropout=dropout)); cur = chs[i]
                if ress[i] in attn_resolutions:
                    blocks.append(AttnBlock(cur, head_dim))
            up = Upsample(cur, cur) if i != 0 else nn.Identity()
            self.levels.append(nn.ModuleDict({"blocks": nn.Sequential(*blocks), "up": up}))
        self.out = nn.Sequential(norm(cur), nn.SiLU(), nn.Conv2d(cur, in_ch, 3, padding=1))

    def forward(self, zs: dict[int, torch.Tensor]):
        top = len(self.ress) - 1
        h = self.mid(self.z_in[str(self.ress[top])](zs[self.ress[top]]))
        for j, i in enumerate(reversed(range(len(self.ress)))):
            r = self.ress[i]
            if i != top and r in zs:
                h = h + self.z_in[str(r)](zs[r])                # inject this level's latent
            h = self.levels[j]["up"](self.levels[j]["blocks"](h))
        return self.out(h)


class HierarchicalLatentVAE(nn.Module):
    def __init__(self, in_ch: int = 16, in_res: int = 16, ch: int = 128, ch_mult=(1, 2, 3), num_res_blocks: int = 2,
                 attn_resolutions=(8, 4), z_levels=((4, 32), (8, 16)), dropout: float = 0.0, head_dim: int = 64):
        super().__init__()
        chs = [ch * m for m in ch_mult]
        ress = [in_res >> i for i in range(len(chs))]                  # e.g. [16, 8, 4]
        z_levels = sorted(((int(r), int(c)) for r, c in z_levels), key=lambda rc: rc[0])   # coarse first
        for r, _ in z_levels:
            assert r in ress, f"latent resolution {r} not in the encoder's resolutions {ress}"
        self.z_levels = z_levels
        self.z_shape = (sum(c * r * r for r, c in z_levels),)

        # ---------------- encoder (bottom-up), a head at every latent resolution
        self.conv_in = nn.Conv2d(in_ch, chs[0], 3, padding=1)
        self.down = nn.ModuleList()
        cur = chs[0]
        for i, c in enumerate(chs):
            blocks = []
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(cur, c, dropout=dropout)); cur = c
                if ress[i] in attn_resolutions:
                    blocks.append(AttnBlock(cur, head_dim))
            if i == len(chs) - 1:
                blocks += [ResBlock(cur, cur, dropout=dropout), AttnBlock(cur, head_dim), ResBlock(cur, cur, dropout=dropout)]
            self.down.append(nn.ModuleDict({"blocks": nn.Sequential(*blocks),
                                            "down": Downsample(cur, cur) if i != len(chs) - 1 else nn.Identity()}))
        self.heads = nn.ModuleDict({str(r): nn.Sequential(norm(chs[ress.index(r)]), nn.SiLU(),
                                                          nn.Conv2d(chs[ress.index(r)], 2 * c, 3, padding=1))
                                    for r, c in z_levels})
        self.ress = ress
        self.decoder = _Decoder(in_ch, chs, ress, z_levels, num_res_blocks, attn_resolutions, dropout, head_dim)

    # flat vector (coarse first) <-> per-level tensors
    def split(self, z: torch.Tensor) -> dict[int, torch.Tensor]:
        out, s = {}, 0
        for r, c in self.z_levels:
            n = c * r * r
            out[r] = z[:, s:s + n].reshape(-1, c, r, r)
            s += n
        return out

    def encode(self, x):
        h = self.conv_in(x)
        mus, logvars = [], []
        feats = {}
        for i, lvl in enumerate(self.down):
            h = lvl["blocks"](h)
            feats[self.ress[i]] = h
            h = lvl["down"](h)
        for r, _ in self.z_levels:
            mu, logvar = self.heads[str(r)](feats[r]).chunk(2, dim=1)
            mus.append(mu.flatten(1)); logvars.append(logvar.flatten(1))
        return torch.cat(mus, 1), torch.cat(logvars, 1).clamp(-30.0, 20.0)

    def decode(self, z):
        return self.decoder(self.split(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)   # reparameterization
        return self.decode(z), mu, logvar
