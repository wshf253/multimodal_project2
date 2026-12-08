"""FID vs sampler / NFE for one checkpoint (no retraining) — for the report's sampling analysis.

    uv run python tools/sampler_sweep.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow
    uv run python tools/sampler_sweep.py --ckpt runs/diffusion/ckpt/best.pt --out outputs/diffusion \
        --grid "method.sampler=ddim method.steps=50" "method.sampler=dpmpp_2m method.steps=20"
        -> outputs/<model>/sampler_sweep.json   (one row per setting: sampler, steps, NFE, FID per reference, seconds)

* Without --grid, a preset sweep for the checkpoint's kind is used (all within the 50-NFE budget).
* Every setting uses the same 10,000 initial noises (--seed), so differences come from the sampler alone.
* Choose the setting by the FIRST reference (training statistics). The test statistics are only reported,
  so the sampler is not tuned on the test set.
* Plot it with tools/plot_curves.py --sweep outputs/<model>/sampler_sweep.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from common.ckpt import load_sampler
from common.fid import FIDEvaluator
from common.generate import decode_to_uint8, generate_latents

PRESETS = {
    "flow": [f"method.sampler=euler method.steps={s}" for s in (5, 10, 25, 50)]
            + [f"method.sampler=heun method.steps={s}" for s in (3, 5, 10, 25)],
    "diffusion": [f"method.sampler=ddim method.steps={s}" for s in (5, 10, 25, 50)]
                 + [f"method.sampler=dpmpp_2m method.steps={s}" for s in (5, 10, 25, 50)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", nargs="*", default=None, help='settings, each a quoted string of overrides')
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=1000)
    ap.add_argument("--ref_stats", nargs="+", default=["cache/fid_stats/ffhq_train60k_clean.npz",
                                                       "cache/fid_stats/ffhq_test10k_clean.npz"])
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    kind = torch.load(args.ckpt, map_location="cpu", weights_only=False)["kind"]
    grid = args.grid if args.grid is not None else PRESETS.get(kind)
    if not grid:
        raise SystemExit(f"no preset sweep for '{kind}' (the VAE has a single 1-pass sampler); pass --grid")
    fid = FIDEvaluator(args.ref_stats, device="cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sampler_sweep.json"
    rows = json.loads(path.read_text())["rows"] if path.is_file() else []
    done = {r["setting"] for r in rows}
    for setting in grid:
        if setting in done:
            print(f"[skip] {setting} (already in {path})")
            continue
        S = load_sampler(args.ckpt, setting.split(), amp=not args.no_amp)
        t0 = time.time()
        x, nfe = generate_latents(S.method, S.model, args.n, seed=args.seed, batch_size=args.batch_size,
                                  device=S.device, amp=S.amp)
        gen_s = time.time() - t0
        scores = fid(decode_to_uint8(S.ae, S.normalizer, x))
        d = S.method.describe()
        rows.append({"setting": setting, "sampler": d["sampler"], "steps": d.get("steps"), "nfe": nfe,
                     "fid": scores, "sample_seconds": gen_s, "n": args.n, "seed": args.seed, "ckpt_step": S.step})
        print(f"{setting:45s} NFE {nfe:3d}  " + "  ".join(f"{k}={v:.3f}" for k, v in scores.items())
              + f"  ({gen_s:.0f}s sampling)")
        path.write_text(json.dumps({"ckpt": args.ckpt, "kind": kind, "rows": rows}, indent=1))
        del S
        torch.cuda.empty_cache()
    first = next(iter(fid.refs))
    best = min(rows, key=lambda r: r["fid"].get(first, float("inf")))
    print(f"best by {first}: {best['setting']} (NFE {best['nfe']}, FID {best['fid'][first]:.3f})\nsaved: {path}")


if __name__ == "__main__":
    main()
