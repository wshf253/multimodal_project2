"""Encode the 60,000 training images (+ horizontal flips) with the FLUX AE once, cache them, and compute per-channel normalization stats.

Outputs (default cache/latents/):
    train_latents.pt  {'h': [60000,16,16,16], 'h_flip': [60000,16,16,16] | None, 'file_idx': [60000]}
                      * stores raw (unnormalized) latents h. Normalize them in training code with LatentNormalizer.
    latent_stats.pt   {'mean': [16], 'std': [16]}  <- computed from original training latents only (no flips)
    latent_stats.json human-readable copy for the report
    preview_recon.png top: originals / bottom: cached latents -> decoded (AE sanity check)
"""
import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.ae import FluxAE, LatentNormalizer
from common.data import ImageFiles, split_files
from common.imageio import save_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/ffhq/thumbnails128x128")
    ap.add_argument("--ae", default="checkpoints/flux-vae")
    ap.add_argument("--out", default="cache/latents")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--no_flip", action="store_true", help="do not create horizontally flipped latents")
    ap.add_argument("--store_dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N images")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    store_dtype = torch.float16 if args.store_dtype == "fp16" else torch.float32
    flip = not args.no_flip

    files = split_files(args.data_root, "train")          # only 00000-59999
    if args.limit:
        files = files[: args.limit]
    n = len(files)
    loader = DataLoader(ImageFiles(files), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    ae = FluxAE(args.ae, device=args.device)

    H = torch.empty(n, 16, 16, 16, dtype=store_dtype)
    HF = torch.empty_like(H) if flip else None
    file_idx = torch.empty(n, dtype=torch.long)
    s1 = torch.zeros(16, dtype=torch.float64)
    s2 = torch.zeros(16, dtype=torch.float64)

    t0, pos = time.time(), 0
    for imgs, idx in tqdm(loader, desc="encode train"):
        b = imgs.shape[0]
        batch = torch.cat([imgs, imgs.flip(-1)]) if flip else imgs
        h = ae.encode(batch)                              # fp32 [2B or B,16,16,16]
        h_orig = h[:b]
        assert h_orig.shape[1:] == (16, 16, 16), h_orig.shape
        H[pos:pos + b] = h_orig.to(store_dtype).cpu()
        if flip:
            HF[pos:pos + b] = h[b:].to(store_dtype).cpu()
        file_idx[pos:pos + b] = idx
        hd = h_orig.double()
        s1 += hd.sum(dim=(0, 2, 3)).cpu()
        s2 += (hd ** 2).sum(dim=(0, 2, 3)).cpu()
        pos += b
    assert pos == n
    print(f"encoding done: {n:,} images{' (+flips)' if flip else ''}, {time.time() - t0:.1f}s")

    cnt = n * 16 * 16
    mean = s1 / cnt
    std = (s2 / cnt - mean ** 2).clamp_min(0).sqrt()
    stats = {"mean": mean.float(), "std": std.float(), "num_images": n,
             "note": "per-channel stats over train split (file 00000-59999), original images only, AE posterior mean"}
    torch.save({"h": H, "h_flip": HF, "file_idx": file_idx,
                "meta": {"ae": str(args.ae), "store_dtype": args.store_dtype, "flip": flip}},
               out / "train_latents.pt")
    torch.save(stats, out / "latent_stats.pt")
    (out / "latent_stats.json").write_text(json.dumps(
        {"mean": mean.tolist(), "std": std.tolist(), "num_images": n}, indent=2))

    # ---- checks: after normalization mean≈0, std≈1 / decoding preview
    norm = LatentNormalizer(stats["mean"], stats["std"])
    x = norm.normalize(H[: min(n, 5000)].float())
    print("per-channel mean:", " ".join(f"{v:+.3f}" for v in mean.tolist()))
    print("per-channel std :", " ".join(f"{v:.3f}" for v in std.tolist()))
    print(f"after normalization: mean {x.mean():+.4f}, std {x.std():.4f}  (should be ≈0, ≈1)")

    k = min(8, n)
    orig = torch.stack([ImageFiles(files)[i][0] for i in range(k)])
    rec = ae.decode(norm.denormalize(norm.normalize(H[:k].float())))
    save_grid(torch.cat([orig, rec.cpu()]), out / "preview_recon.png", nrow=k)
    print(f"saved: {out}/train_latents.pt, latent_stats.pt, preview_recon.png")


if __name__ == "__main__":
    main()
