"""Generate submission images from a checkpoint (EMA weights).

    python sample.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow
        -> outputs/flow/fid/00000.png ... 09999.png    (10,000 images for FID, seed 0)
           outputs/flow/qual/00000.png ... 00019.png   (20 images for qualitative grading, separate seed — no overlap with the FID set)
           outputs/flow/sample_meta.json                 (sampler, NFE, seeds, parameter count, etc. for the report)
    Try a different sampler:  --set method.sampler=euler method.steps=50
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from common.ae import FluxAE, LatentNormalizer
from common.budget import check_param_cap
from common.config import apply_overrides
from common.fid import FIDEvaluator
from common.generate import decode_to_uint8, generate_latents
from common.imageio import check_png_folder, save_uint8_batch
from methods import build_method
from models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--qual_n", type=int, default=20)
    ap.add_argument("--qual_seed", type=int, default=20261216)
    ap.add_argument("--batch_size", type=int, default=1000)
    ap.add_argument("--set", nargs="*", default=[], help="override sampler settings (only method.* is meaningful)")
    ap.add_argument("--ref_stats", nargs="*", default=[], help="if given, also compute FID right after generation")
    ap.add_argument("--no_amp", action="store_true", help="sample in fp32 instead of bf16")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = apply_overrides(ck["cfg"], args.set)
    kind = ck["kind"]
    model = build_model(cfg["model"])
    model.load_state_dict(ck["ema"])
    model = model.to(device).eval()
    n_params = check_param_cap(model, kind)
    method = build_method(kind, cfg["method"])
    normalizer = LatentNormalizer.load(cfg["data"]["stats"])
    ae = FluxAE(cfg["ae"], device=device)
    amp = not args.no_amp and device.type == "cuda"

    out = Path(args.out)
    meta = {"ckpt": str(args.ckpt), "ckpt_step": ck["step"], "kind": kind, "n_params": n_params,
            "method": method.describe(), "amp_bf16": amp, "sets": {}}
    for sub, n, seed in [("fid", args.n, args.seed), ("qual", args.qual_n, args.qual_seed)]:
        if n <= 0:
            continue
        t0 = time.time()
        x, nfe = generate_latents(method, model, n, seed=seed, batch_size=args.batch_size, device=device, amp=amp)
        imgs = decode_to_uint8(ae, normalizer, x)
        save_uint8_batch(imgs, out / sub, start_idx=0)
        check_png_folder(out / sub, expected=n)
        meta["sets"][sub] = {"n": n, "seed": seed, "nfe_per_image": nfe, "seconds": time.time() - t0}
        print(f"[{sub}] saved {n} images, NFE {nfe}, {time.time() - t0:.1f}s -> {out / sub}")
        if sub == "fid" and args.ref_stats:
            scores = FIDEvaluator(args.ref_stats, device=str(device))(imgs)
            meta["sets"][sub]["fid"] = scores
            print("  FID: " + ", ".join(f"{k}={v:.3f}" for k, v in scores.items()))
    (out / "sample_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"saved: {out / 'sample_meta.json'}")


if __name__ == "__main__":
    main()
