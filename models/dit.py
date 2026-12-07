"""Model 3: Transformer for flow matching (DiT style, adaLN-Zero).

Split the 16x16 latent into 2x2 patches -> 64 tokens -> Transformer -> per-token velocity -> back to [B,16,16,16].
The timestep t ∈ [0,1] goes through a sinusoidal embedding (t*1000) -> MLP, which drives each block's adaLN (shift/scale/gate).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .layers import timestep_embedding


def sincos_pos_embed_2d(dim: int, grid: int) -> torch.Tensor:
    """[grid*grid, dim] fixed 2D sin-cos positional embedding (MAE/DiT style)"""
    def emb_1d(d, pos):
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)
    gh, gw = np.meshgrid(np.arange(grid, dtype=np.float64), np.arange(grid, dtype=np.float64), indexing="ij")
    emb = np.concatenate([emb_1d(dim // 2, gh), emb_1d(dim // 2, gw)], axis=1)
    return torch.from_numpy(emb).float()


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool = True):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, qk_norm: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads, qk_norm)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        sh1, sc1, g1, sh2, sc2, g2 = self.adaLN(c).chunk(6, dim=-1)
        x = x + g1[:, None] * self.attn(modulate(self.norm1(x), sh1, sc1))
        x = x + g2[:, None] * self.mlp(modulate(self.norm2(x), sh2, sc2))
        return x


class DiT(nn.Module):
    def __init__(self, in_ch: int = 16, in_res: int = 16, patch: int = 2, hidden: int = 512, depth: int = 10,
                 heads: int = 8, mlp_ratio: float = 4.0, qk_norm: bool = True, t_scale: float = 1000.0,
                 freq_dim: int = 256):
        super().__init__()
        assert in_res % patch == 0
        self.in_ch, self.patch, self.grid = in_ch, patch, in_res // patch
        self.t_scale, self.freq_dim = t_scale, freq_dim
        self.x_embed = nn.Conv2d(in_ch, hidden, patch, stride=patch)
        self.register_buffer("pos_embed", sincos_pos_embed_2d(hidden, self.grid)[None], persistent=False)
        self.t_embed = nn.Sequential(nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList([DiTBlock(hidden, heads, mlp_ratio, qk_norm) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))
        self.final_linear = nn.Linear(hidden, patch * patch * in_ch)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        w = self.x_embed.weight
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embed.bias)
        nn.init.normal_(self.t_embed[0].weight, std=0.02)
        nn.init.normal_(self.t_embed[2].weight, std=0.02)
        for blk in self.blocks:                         # adaLN-Zero: every block starts as the identity
            nn.init.zeros_(blk.adaLN[-1].weight); nn.init.zeros_(blk.adaLN[-1].bias)
        for m in (self.final_adaLN[-1], self.final_linear):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, t):
        b = x.shape[0]
        h = self.x_embed(x).flatten(2).transpose(1, 2) + self.pos_embed.to(x.dtype)        # [B, N, D]
        c = self.t_embed(timestep_embedding(t * self.t_scale, self.freq_dim))
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        h = self.final_linear(modulate(self.final_norm(h), shift, scale))                  # [B, N, p*p*C]
        p, g = self.patch, self.grid
        h = h.reshape(b, g, g, p, p, self.in_ch).permute(0, 5, 1, 3, 2, 4)
        return h.reshape(b, self.in_ch, g * p, g * p)
