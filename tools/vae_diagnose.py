"""Why is a latent VAE's sample FID high? Separates the two usual causes.

    uv run python tools/vae_diagnose.py --ckpt runs/vae_b1/ckpt/best.pt
        -> prints a table and writes runs/<name>/diagnose.json and runs/<name>/diagnose.png
           (rows of diagnose.png: AE decode of real latents | VAE reconstruction | VAE prior sample)

On 10,000 training latents (fixed seed) and 10,000 prior samples z ~ N(0, I) it measures:
* FID (vs training stats) of (a) VAE reconstructions D(mu(x)) and (b) prior samples D(z).
    (a) high          -> reconstruction-limited: the latent z is too small or too regularized; the decoder outputs an
                         average ("blurry") latent. Fix: larger / more spatial z, or smaller β.
    (a) low, (b) high -> prior hole: z ~ N(0,I) lands where the encoder never puts data.
                         Fix: larger β (or fewer latent dims) so the aggregate posterior fills N(0, I).
* reconstruction MSE per dimension (normalized latents, data variance = 1)
* detail energy: energy of each latent minus its 2x2-blurred copy, relative to real latents (1.0 = as sharp as
  real data; well below 1 = blurry latents, which the FLUX decoder turns into smooth or smeared faces)
* aggregate posterior: mean over dims of Var[mu] + E[sigma^2] (1.0 if it matches the prior), KL per dim, active units
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
import torch.nn.functional as F

from common.ckpt import load_sampler
from common.fid import FIDEvaluator
from common.generate import decode_to_uint8, make_noise
from common.imageio import save_grid
from methods.base import autocast


def detail_energy(x: torch.Tensor) -> float:
    blur = F.interpolate(F.avg_pool2d(x, 2), scale_factor=2, mode="nearest")
    return float((x - blur).pow(2).mean())


@torch.no_grad()
def batched(fn, x, bs=1000):
    outs = [fn(x[s:s + bs]) for s in range(0, len(x), bs)]
    return tuple(torch.cat(o) for o in zip(*outs)) if isinstance(outs[0], tuple) else torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latents", default="cache/latents/train_latents.pt")
    ap.add_argument("--ref_stats", default="cache/fid_stats/ffhq_train60k_clean.npz")
    args = ap.parse_args()

    S = load_sampler(args.ckpt)
    assert S.kind == "vae", f"{args.ckpt} is a {S.kind} checkpoint"
    dev, model = S.device, S.model
    cache = torch.load(args.latents, map_location="cpu", weights_only=False)
    g = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(len(cache["h"]), generator=g)[:args.n]
    x = S.normalizer.normalize(cache["h"][idx].float())                  # real normalized latents [n,16,16,16]

    def enc(b):
        with autocast(S.amp):
            mu, logvar = model.encode(b.to(dev))
        return mu.float().cpu(), logvar.float().cpu()

    def dec(z):
        with autocast(S.amp):
            return model.decode(z.to(dev)).float().cpu()

    mu, logvar = batched(enc, x)
    recon = batched(dec, mu)
    prior = batched(dec, make_noise(S.noise_shape(), args.n, args.seed))

    var = logvar.exp()
    kl_dim = 0.5 * (mu.pow(2) + var - 1 - logvar).mean(0)                # per latent dim
    agg = (mu.var(0) + var.mean(0))                                       # aggregate posterior variance per dim
    d_real = detail_energy(x)
    res = {
        "ckpt": args.ckpt, "step": S.step, "beta": S.cfg["method"].get("beta"), "z_shape": list(S.noise_shape()),
        "recon_mse_per_dim": float((recon - x).pow(2).mean()),
        "std": {"real": float(x.std()), "recon": float(recon.std()), "prior_sample": float(prior.std())},
        "detail_energy_vs_real": {"recon": detail_energy(recon) / d_real, "prior_sample": detail_energy(prior) / d_real},
        "kl_per_image": float(kl_dim.sum()), "kl_per_dim_mean": float(kl_dim.mean()),
        "dims_with_kl_below_0.01": int((kl_dim < 0.01).sum()), "z_dims": int(kl_dim.numel()),
        "active_units": int((mu.var(0) > 1e-2).sum()),
        "aggregate_posterior_var": {"mean": float(agg.mean()), "min": float(agg.min()), "max": float(agg.max())},
    }
    levels = None                                                        # hierarchical VAEs: per-level breakdown
    if hasattr(model, "z_levels"):                                       # independent levels (hvae)
        levels = [(f"{c}x{r}x{r}", c * r * r) for r, c in model.z_levels]
    elif hasattr(getattr(model, "decoder", None), "eps_shapes"):         # top-down blocks (tdvae), grouped by resolution
        groups: dict[str, int] = {}
        for c, r, _ in model.decoder.eps_shapes:
            key = f"{r}x{r} ({sum(1 for _, rr, _ in model.decoder.eps_shapes if rr == r)} blocks x {c} ch)"
            groups[key] = groups.get(key, 0) + c * r * r
        levels = list(groups.items())
    if levels:
        res["levels"], s = {}, 0
        for name, n in levels:
            sl = slice(s, s + n)
            s += n
            res["levels"][name] = {"kl_per_image": float(kl_dim[sl].sum()),
                                   "active_units": int((mu[:, sl].var(0) > 1e-2).sum()), "dims": n}

    fid = FIDEvaluator([args.ref_stats], device=str(dev))
    ref = next(iter(fid.refs))
    imgs_recon = decode_to_uint8(S.ae, S.normalizer, recon)
    imgs_prior = decode_to_uint8(S.ae, S.normalizer, prior)
    res["fid"] = {"vae_recon": fid(imgs_recon)[ref], "prior_sample": fid(imgs_prior)[ref], "reference": ref}

    run_dir = Path(args.ckpt).resolve().parent.parent
    grid = torch.cat([decode_to_uint8(S.ae, S.normalizer, x[:8]), imgs_recon[:8], imgs_prior[:8]])
    save_grid(grid, run_dir / "diagnose.png", nrow=8)
    (run_dir / "diagnose.json").write_text(json.dumps(res, indent=1))

    f = res["fid"]
    print(f"\n{run_dir.name} (β={res['beta']}, z={'x'.join(map(str, res['z_shape']))}, step {S.step:,})")
    print(f"  FID  VAE reconstruction {f['vae_recon']:.2f}   prior sample {f['prior_sample']:.2f}   (AE floor ~5)")
    print(f"  recon MSE/dim {res['recon_mse_per_dim']:.3f} (data var 1)   detail energy vs real: "
          f"recon {res['detail_energy_vs_real']['recon']:.2f}, prior {res['detail_energy_vs_real']['prior_sample']:.2f}")
    print(f"  std real {res['std']['real']:.2f} / recon {res['std']['recon']:.2f} / prior {res['std']['prior_sample']:.2f}")
    print(f"  KL/image {res['kl_per_image']:.1f} nats, active units {res['active_units']}/{res['z_dims']}, "
          f"aggregate posterior var {res['aggregate_posterior_var']['mean']:.2f} (prior = 1)")
    for name, lv in res.get("levels", {}).items():
        print(f"    level {name}: KL {lv['kl_per_image']:.1f} nats, active {lv['active_units']}/{lv['dims']}")
    verdict = ("reconstruction-limited: increase latent capacity (more spatial z) or lower β"
               if f["vae_recon"] > 0.5 * f["prior_sample"] else
               "prior hole: reconstructions are much better than samples; raise β or shrink z")
    print(f"  -> {verdict}\nsaved: {run_dir / 'diagnose.json'}, {run_dir / 'diagnose.png'}")


if __name__ == "__main__":
    main()
