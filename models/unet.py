"""Model 2: Latent diffusion U-Net (ADM style) — residual blocks + self-attention + timestep embedding.

Input: noisy latent x_t [B,16,16,16], timestep t [B] (0..T-1, float)
Output: the prediction (eps / v / x0 depending on the method config), same shape as the input
"""
from __future__ import annotations

import torch
from torch import nn

from .layers import AttnBlock, Downsample, EmbSequential, ResBlock, Upsample, norm, timestep_embedding, zero_module


class UNet(nn.Module):
    def __init__(self, in_ch: int = 16, in_res: int = 16, ch: int = 192, ch_mult=(1, 2, 2), num_res_blocks: int = 2,
                 attn_resolutions=(16, 8, 4), head_dim: int = 64, dropout: float = 0.0):
        super().__init__()
        self.ch = ch
        emb_dim = 4 * ch
        self.time_embed = nn.Sequential(nn.Linear(ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))

        self.input_blocks = nn.ModuleList([EmbSequential(nn.Conv2d(in_ch, ch, 3, padding=1))])
        skip_chs, cur, res = [ch], ch, in_res
        for level, mult in enumerate(ch_mult):
            for _ in range(num_res_blocks):
                layers = [ResBlock(cur, ch * mult, emb_dim, dropout)]
                cur = ch * mult
                if res in attn_resolutions:
                    layers.append(AttnBlock(cur, head_dim))
                self.input_blocks.append(EmbSequential(*layers))
                skip_chs.append(cur)
            if level != len(ch_mult) - 1:
                self.input_blocks.append(EmbSequential(Downsample(cur, cur)))
                skip_chs.append(cur)
                res //= 2

        self.middle = EmbSequential(ResBlock(cur, cur, emb_dim, dropout), AttnBlock(cur, head_dim),
                                    ResBlock(cur, cur, emb_dim, dropout))

        self.output_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            for i in range(num_res_blocks + 1):
                layers = [ResBlock(cur + skip_chs.pop(), ch * mult, emb_dim, dropout)]
                cur = ch * mult
                if res in attn_resolutions:
                    layers.append(AttnBlock(cur, head_dim))
                if level != 0 and i == num_res_blocks:
                    layers.append(Upsample(cur, cur))
                    res *= 2
                self.output_blocks.append(EmbSequential(*layers))
        assert not skip_chs and res == in_res
        self.out = nn.Sequential(norm(cur), nn.SiLU(), zero_module(nn.Conv2d(cur, in_ch, 3, padding=1)))

    def forward(self, x, t):
        # the sinusoidal input to time_embed is built in fp32; later ops follow autocast
        emb = self.time_embed(timestep_embedding(t, self.ch))
        hs = []
        h = x
        for blk in self.input_blocks:
            h = blk(h, emb)
            hs.append(h)
        h = self.middle(h, emb)
        for blk in self.output_blocks:
            h = blk(torch.cat([h, hs.pop().to(h.dtype)], dim=1), emb)
        return self.out(h)

