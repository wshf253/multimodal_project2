"""Nearest-neighbor check for the report: generated samples beside their closest training images.

    uv run python tools/nearest_neighbors.py --samples outputs/vae/qual outputs/diffusion/qual outputs/flow/qual
        -> outputs/<model>/nn_<metric>.png          8 generated images (rows), each followed by its k nearest
                                                     training images; label = distance, file number, (m) = mirrored
           outputs/<model>/nn_<metric>_closest.png  the 8 images of outputs/<model>/fid (10k) closest to any training
                                                     image, beside that image: the strongest memorization check
           outputs/<model>/nn_<metric>.json          indices, distances and the distance summary below

* The 8 shown samples are the first 8 files of the folder (no hand-picking).
* Search space: all 60,000 training images (00000-59999). Training used horizontal flips, so each query is compared
  in both orientations; a match on the mirrored image is shown mirrored and marked (m).
* Metrics (--metrics): inception = L2 between clean-fid Inception features (what FID sees), pixel = L2 between
  RGB images in [0,1], latent = L2 between normalized FLUX AE latents.
* Summary: the nearest-training-image distance of the generated images in <model>/fid, next to the same distance
  for real training images to the rest of the training set (leave-one-out). Generated images that are much closer
  to the training set than training images are to each other would indicate copying.
* The first run caches the training images and their features under cache/nn/ (about 3.5 GB).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from common.data import ImageFiles, load_png_uint8, split_files

N_TRAIN = 60_000


# ---------------------------------------------------------------------------- training bank
def train_images(data_root: str, cache_dir: Path, num_workers: int) -> np.ndarray:
    """uint8 [60000,128,128,3] memmap of the training split (files 00000-59999 in order)."""
    path = cache_dir / "train_u8.npy"
    if not path.is_file():
        files = split_files(data_root, "train")
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(files), 128, 128, 3))
        loader = torch.utils.data.DataLoader(ImageFiles(files), batch_size=500, num_workers=num_workers)
        pos = 0
        for imgs, idx in tqdm(loader, desc="cache train images"):
            assert (idx == torch.arange(pos, pos + len(idx))).all()
            arr[pos:pos + len(imgs)] = imgs.permute(0, 2, 3, 1).numpy()
            pos += len(imgs)
        arr.flush()
        del arr
        tmp.rename(path)
    arr = np.load(path, mmap_mode="r")
    assert arr.shape == (N_TRAIN, 128, 128, 3), arr.shape
    return arr


def to_tensor(arr_nhwc) -> torch.Tensor:
    return torch.from_numpy(np.array(arr_nhwc)).permute(0, 3, 1, 2)      # copy: the memmap is read-only


class Features:
    """Feature extractor for one metric: uint8 images [N,3,128,128] -> float32 [N,D] (CPU)."""

    def __init__(self, metric: str, device, ae_path: str, latent_stats: str):
        self.metric, self.device = metric, torch.device(device)
        self.ae_path, self.latent_stats = ae_path, latent_stats
        self._ae = self._norm = None

    def __call__(self, imgs: torch.Tensor, chunk: int = 2000) -> torch.Tensor:
        out = []
        for s in range(0, len(imgs), chunk):
            x = imgs[s:s + chunk]
            if self.metric == "pixel":
                out.append(x.float().div(255).flatten(1))
            elif self.metric == "inception":
                from common.fid import inception_features
                out.append(torch.from_numpy(inception_features(x, self.device)).float())
            else:                                                    # latent
                if self._ae is None:
                    from common.ae import FluxAE, LatentNormalizer
                    self._ae = FluxAE(self.ae_path, device=self.device)
                    self._norm = LatentNormalizer.load(self.latent_stats)
                hs = [self._norm.normalize(self._ae.encode(x[i:i + 100]).cpu()) for i in range(0, len(x), 100)]
                out.append(torch.cat(hs).flatten(1))
        return torch.cat(out)

    def bank(self, train_u8: np.ndarray, cache_dir: Path, latents: str) -> torch.Tensor:
        """Features of the 60,000 training images (row i = file i)."""
        if self.metric == "pixel":
            return None                                              # streamed from train_u8 (too large to copy)
        if self.metric == "latent":
            cache = torch.load(latents, map_location="cpu", weights_only=False)
            if len(cache["file_idx"]) != N_TRAIN:
                raise SystemExit(f"{latents} holds {len(cache['file_idx'])} latents, expected {N_TRAIN:,}")
            from common.ae import LatentNormalizer
            h = LatentNormalizer.load(self.latent_stats).normalize(cache["h"].float())
            order = torch.argsort(cache["file_idx"])
            assert (cache["file_idx"][order] == torch.arange(N_TRAIN)).all(), "latent cache must cover files 0-59999"
            return h[order].flatten(1)
        path = cache_dir / "train_inception.npy"
        if not path.is_file():
            feats = np.concatenate([self(to_tensor(train_u8[s:s + 5000])).numpy()
                                    for s in tqdm(range(0, N_TRAIN, 5000), desc="inception features (train)")])
            np.save(path, feats.astype(np.float32))
        return torch.from_numpy(np.load(path))


# ---------------------------------------------------------------------------- search
@torch.no_grad()
def _rows(bank, train_u8, idx, device) -> torch.Tensor:
    if bank is None:                                                  # pixel metric: rows of the image memmap
        return to_tensor(train_u8[idx.cpu().numpy()]).to(device).float().div(255).flatten(1)
    return bank[idx.cpu()].to(device)


def knn(q: torch.Tensor, bank, train_u8, device, k: int, exclude: torch.Tensor | None = None, chunk: int = 5000):
    """L2 k-nearest neighbors of q [Q,D] among the 60k training rows -> (dist [Q,k], idx [Q,k]).
    exclude[i] = training index that query i may not match (leave-one-out), or -1.
    The search uses |q|^2 + |b|^2 - 2 q.b (fast, slightly inexact in float32); the final candidates are then
    re-ranked with exact distances, so a duplicate of a training image reads exactly 0."""
    q = q.to(device)
    qn = q.pow(2).sum(1, keepdim=True)
    kk = k + 8                                                        # spare candidates for the exact re-rank
    best_d = torch.full((len(q), kk), float("inf"), device=device)
    best_i = torch.full((len(q), kk), -1, dtype=torch.long, device=device)
    for s in range(0, N_TRAIN, chunk):
        if bank is None:
            b = _rows(None, train_u8, torch.arange(s, min(s + chunk, N_TRAIN)), device)
        else:
            b = bank[s:s + chunk].to(device)
        d2 = (qn + b.pow(2).sum(1)[None] - 2 * q @ b.T).clamp_min(0)
        idx = torch.arange(s, s + len(b), device=device)
        if exclude is not None:
            d2[exclude.to(device)[:, None] == idx[None]] = float("inf")
        d = torch.cat([best_d, d2], 1)
        i = torch.cat([best_i, idx[None].expand(len(q), -1)], 1)
        best_d, pos = d.topk(kk, dim=1, largest=False)
        best_i = i.gather(1, pos)
    exact = torch.stack([(q[r:r + 1] - _rows(bank, train_u8, best_i[r], device)).norm(dim=1) for r in range(len(q))])
    exact, pos = exact.sort(dim=1)
    return exact[:, :k].cpu(), best_i.gather(1, pos)[:, :k].cpu()


def knn_flip(feat: Features, imgs, bank, train_u8, device, k, exclude=None):
    """Nearest training images over both orientations of each query -> (dist, idx, mirrored) [Q,k]."""
    d0, i0 = knn(feat(imgs), bank, train_u8, device, k, exclude)
    d1, i1 = knn(feat(imgs.flip(-1)), bank, train_u8, device, k, exclude)
    d, i = torch.cat([d0, d1], 1), torch.cat([i0, i1], 1)
    m = torch.cat([torch.zeros_like(i0, dtype=torch.bool), torch.ones_like(i1, dtype=torch.bool)], 1)
    order = d.argsort(1)
    d, i, m = d.gather(1, order), i.gather(1, order), m.gather(1, order)
    out_d, out_i, out_m = [], [], []
    for r in range(len(d)):                                          # drop the second orientation of the same image
        seen, keep = set(), []
        for c in range(d.shape[1]):
            if int(i[r, c]) not in seen:
                seen.add(int(i[r, c]))
                keep.append(c)
        keep = keep[:k]
        out_d.append(d[r, keep]); out_i.append(i[r, keep]); out_m.append(m[r, keep])
    return torch.stack(out_d), torch.stack(out_i), torch.stack(out_m)


# ---------------------------------------------------------------------------- figure
def _font(size=11):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                                # Pillow < 10.1
        return ImageFont.load_default()


def nn_figure(queries: torch.Tensor, d, idx, mirrored, train_u8, path: Path, title: str, q_labels=None):
    """Rows: generated image | gap | k nearest training images, with a label strip under each tile."""
    n, k = idx.shape
    T, gap, lab, head = 128, 12, 16, 20
    font = _font()
    title_w = int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(title, font=font)) + 8
    W, H = T + gap + max(T * k, title_w), head + n * (T + lab)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "generated", fill="black", font=font)
    draw.text((T + gap + 4, 4), title, fill="black", font=font)
    for r in range(n):
        y = head + r * (T + lab)
        canvas.paste(Image.fromarray(queries[r].permute(1, 2, 0).numpy()), (0, y))
        if q_labels is not None:
            draw.text((2, y + T + 2), q_labels[r], fill="black", font=font)
        for c in range(k):
            t = int(idx[r, c])
            img = train_u8[t][:, ::-1] if mirrored[r, c] else train_u8[t]
            x = T + gap + c * T
            canvas.paste(Image.fromarray(np.ascontiguousarray(img)), (x, y))
            draw.text((x + 2, y + T + 2), f"{float(d[r, c]):.3g}  #{t:05d}{' (m)' if mirrored[r, c] else ''}",
                      fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def summary(x: torch.Tensor) -> dict:
    x = x.double()
    return {"n": len(x), "min": float(x.min()), "p1": float(x.quantile(0.01)), "p5": float(x.quantile(0.05)),
            "median": float(x.median()), "mean": float(x.mean())}


def load_folder(folder: Path, n: int | None) -> tuple[torch.Tensor, list[str]]:
    files = sorted(folder.glob("*.png"))[:n]
    if not files:
        raise SystemExit(f"no PNGs in {folder}")
    return torch.stack([load_png_uint8(p) for p in files]), [p.name for p in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True, help="folders of generated PNGs (e.g. outputs/flow/qual)")
    ap.add_argument("--n", type=int, default=8, help="samples shown per model (the first n files)")
    ap.add_argument("--k", type=int, default=5, help="nearest training images per sample")
    ap.add_argument("--metrics", nargs="+", default=["inception", "pixel"], choices=["inception", "pixel", "latent"])
    ap.add_argument("--dist_folder", default="fid", help="sibling folder of --samples used for the distance summary")
    ap.add_argument("--dist_n", type=int, default=10_000, help="images used for the summary (0 = skip it)")
    ap.add_argument("--data_root", default="data/ffhq/thumbnails128x128")
    ap.add_argument("--cache_dir", default="cache/nn")
    ap.add_argument("--latents", default="cache/latents/train_latents.pt")
    ap.add_argument("--latent_stats", default="cache/latents/latent_stats.pt")
    ap.add_argument("--ae", default="checkpoints/flux-vae")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False                    # exact distances

    cache_dir = Path(args.cache_dir)
    train_u8 = train_images(args.data_root, cache_dir, args.num_workers)
    gen = torch.Generator().manual_seed(0)
    for metric in args.metrics:
        feat = Features(metric, args.device, args.ae, args.latent_stats)
        bank = feat.bank(train_u8, cache_dir, args.latents)
        baseline = None
        for folder in map(Path, args.samples):
            out = folder.parent
            imgs, names = load_folder(folder, args.n)
            d, i, m = knn_flip(feat, imgs, bank, train_u8, args.device, args.k)
            nn_figure(imgs, d, i, m, train_u8, out / f"nn_{metric}.png", f"nearest training images ({metric} L2)")
            res = {"metric": metric, "samples": str(folder), "files": names, "k": args.k,
                   "nn_index": i.tolist(), "nn_dist": d.tolist(), "nn_mirrored": m.tolist()}

            dist_dir = folder.parent / args.dist_folder
            if args.dist_n > 0 and dist_dir.is_dir():
                dimgs, dnames = load_folder(dist_dir, args.dist_n)
                gd, gi, gm = knn_flip(feat, dimgs, bank, train_u8, args.device, 1)
                if baseline is None:                                 # real training images, leave-one-out
                    ti = torch.randperm(N_TRAIN, generator=gen)[:len(dimgs)].sort().values
                    timgs = to_tensor(train_u8[ti.numpy()])
                    bd, _, _ = knn_flip(feat, timgs, bank, train_u8, args.device, 1, exclude=ti)
                    baseline = summary(bd[:, 0])
                top = gd[:, 0].argsort()[:args.n]
                nn_figure(dimgs[top], gd[top], gi[top], gm[top], train_u8, out / f"nn_{metric}_closest.png",
                          f"closest pairs among {len(dimgs):,} generated ({metric} L2)",
                          q_labels=[dnames[t] for t in top.tolist()])
                res["summary"] = {"generated": summary(gd[:, 0]), "train_leave_one_out": baseline,
                                  "closest_files": [dnames[t] for t in top.tolist()]}
                g, b = res["summary"]["generated"], baseline
                print(f"[{metric}] {folder.parent.name}: NN distance median {g['median']:.4g} (min {g['min']:.4g}) "
                      f"vs train leave-one-out median {b['median']:.4g} (min {b['min']:.4g})")
            (out / f"nn_{metric}.json").write_text(json.dumps(res, indent=1))
            print(f"saved: {out / f'nn_{metric}.png'}")


if __name__ == "__main__":
    main()
