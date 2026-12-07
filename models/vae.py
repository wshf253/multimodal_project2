"""Model 1: Latent VAE — a β-VAE on the normalized FLUX latent x (16x16x16).

encoder q_phi(z|x): x -> (mu, logvar), z shape = [z_channels, z_res, z_res]
decoder D_theta(z): z -> x_hat (16x16x16)
generation: z ~ N(0, I) -> D_theta(z)  (one decoder pass)
"""
from __future__ import annotations

import torch
from torch import nn

from .layers import AttnBlock, Downsample, ResBlock, Upsample, norm


class LatentVAE(nn.Module):
    def __init__(self, in_ch: int = 16, in_res: int = 16, ch: int = 128, ch_mult=(1, 2, 3), num_res_blocks: int = 2,
                 attn_resolutions=(4,), z_channels: int = 32, dropout: float = 0.0, head_dim: int = 64):
        super().__init__()
        chs = [ch * m for m in ch_mult]

        # ---------------- encoder
        enc = [nn.Conv2d(in_ch, chs[0], 3, padding=1)]
        cur, res = chs[0], in_res
        for i, c in enumerate(chs):
            for _ in range(num_res_blocks):
                enc.append(ResBlock(cur, c, dropout=dropout)); cur = c
                if res in attn_resolutions:
                    enc.append(AttnBlock(cur, head_dim))
            if i != len(chs) - 1:
                enc.append(Downsample(cur, cur)); res //= 2
        enc += [ResBlock(cur, cur, dropout=dropout), AttnBlock(cur, head_dim), ResBlock(cur, cur, dropout=dropout)]
        self.encoder = nn.Sequential(*enc)   # ResBlock/AttnBlock run unconditionally with the default emb=None
        self.enc_out = nn.Sequential(norm(cur), nn.SiLU(), nn.Conv2d(cur, 2 * z_channels, 3, padding=1))
        self.z_shape = (z_channels, res, res)

        # ---------------- decoder (D_theta: z -> x)
        dec = [nn.Conv2d(z_channels, chs[-1], 3, padding=1)]
        cur = chs[-1]
        dec += [ResBlock(cur, cur, dropout=dropout), AttnBlock(cur, head_dim), ResBlock(cur, cur, dropout=dropout)]
        for i, c in reversed(list(enumerate(chs))):
            for _ in range(num_res_blocks + 1):
                dec.append(ResBlock(cur, c, dropout=dropout)); cur = c
                if res in attn_resolutions:
                    dec.append(AttnBlock(cur, head_dim))
            if i != 0:
                dec.append(Upsample(cur, cur)); res *= 2
        dec += [norm(cur), nn.SiLU(), nn.Conv2d(cur, in_ch, 3, padding=1)]
        self.decoder = nn.Sequential(*dec)
        assert res == in_res

    def encode(self, x):
        mu, logvar = self.enc_out(self.encoder(x)).chunk(2, dim=1)
        return mu, logvar.clamp(-30.0, 20.0)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)   # reparameterization
        return self.decode(z), mu, logvar

