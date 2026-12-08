"""8 x 10 interpolation grid for the report (one per model).

    uv run python tools/interpolate.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow
        -> outputs/flow/interp_8x10.png   (8 rows = 8 endpoint pairs, 10 columns = alpha 0, 1/9, ..., 1)
           outputs/flow/interp_8x10_meta.json  (seed, sampler, NFE, and how the grid was made)

How it is made: each row starts from two independent draws of the model's own input noise, z_a and z_b
(the VAE prior z ~ N(0,I) of shape 32x4x4; the initial Gaussian latent x_T / x_1 of shape 16x16x16 for diffusion
and flow). The 10 columns are spherical interpolations slerp(z_a, z_b, alpha) for alpha = 0, 1/9, ..., 1, each
mapped to an image with the model's normal deterministic sampler (VAE decoder, DDIM eta=0, or the ODE solver)
and decoded with the FLUX AE. Slerp is the default because a linear mix of two Gaussian draws has a smaller norm
than either endpoint (about 0.71x at alpha = 0.5), which is off the noise distribution the model was trained on;
`--mode lerp` gives the linear version for comparison. Endpoints are drawn from a fixed seed, never picked by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from common.ckpt import load_sampler
from common.generate import decode_to_uint8, generate_latents, make_noise
from common.imageio import save_grid


def slerp(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Spherical interpolation per row: a, b [N, ...], t [T] -> [N, T, ...]"""
    af, bf = a.flatten(1).double(), b.flatten(1).double()
    cos = (af * bf).sum(1) / (af.norm(dim=1) * bf.norm(dim=1))
    omega = torch.arccos(cos.clamp(-1, 1))[:, None]                     # [N,1]
    so = torch.sin(omega)
    t = t.double()[None]                                                # [1,T]
    wa, wb = torch.sin((1 - t) * omega) / so, torch.sin(t * omega) / so  # [N,T]
    out = wa[..., None] * af[:, None] + wb[..., None] * bf[:, None]
    return out.float().view(a.shape[0], t.shape[1], *a.shape[1:])


def lerp(a, b, t):
    t = t.view(1, -1, *([1] * (a.ndim - 1)))
    return (1 - t) * a[:, None] + t * b[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="output folder (e.g. outputs/flow)")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026, help="seed for the endpoint noise (fixed, not cherry-picked)")
    ap.add_argument("--mode", choices=["slerp", "lerp"], default="slerp")
    ap.add_argument("--set", nargs="*", default=[], help="sampler overrides, e.g. method.sampler=euler method.steps=50")
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    S = load_sampler(args.ckpt, args.set, amp=not args.no_amp)
    shape = S.noise_shape()
    ends = make_noise(shape, 2 * args.rows, args.seed)
    za, zb = ends[0::2], ends[1::2]
    alphas = torch.linspace(0, 1, args.cols)
    z = (slerp if args.mode == "slerp" else lerp)(za, zb, alphas).reshape(-1, *shape)   # row-major: [rows*cols, ...]

    x, nfe = generate_latents(S.method, S.model, len(z), seed=0, noise=z, batch_size=len(z), device=S.device, amp=S.amp)
    imgs = decode_to_uint8(S.ae, S.normalizer, x)
    out = Path(args.out)
    name = f"interp_{args.rows}x{args.cols}" + ("" if args.mode == "slerp" else "_lerp")
    save_grid(imgs, out / f"{name}.png", nrow=args.cols)

    space = "VAE prior z ~ N(0, I)" if S.kind == "vae" else "initial Gaussian noise latent"
    meta = {"ckpt": args.ckpt, "ckpt_step": S.step, "kind": S.kind, "rows": args.rows, "cols": args.cols,
            "alphas": [round(a, 4) for a in alphas.tolist()], "mode": args.mode, "seed": args.seed,
            "noise_shape": list(shape), "method": S.method.describe(), "nfe_per_image": nfe,
            "how": (f"Each row: two independent draws z_a, z_b of the {space} (shape {'x'.join(map(str, shape))}) "
                    f"from seed {args.seed}; columns are {args.mode}(z_a, z_b, alpha) for alpha = 0..1 in "
                    f"{args.cols} even steps, each generated with the model's deterministic sampler "
                    f"({S.method.describe()['sampler']}, NFE {nfe}) and decoded with the FLUX AE.")}
    (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved: {out / f'{name}.png'}  ({args.rows} rows x {args.cols} cols, {args.mode}, NFE {nfe})")


if __name__ == "__main__":
    main()
