"""FID utilities based on clean-fid (for development / checkpoint selection).

* Features come from clean-fid's standard Inception-v3 ('clean' mode), unchanged.
* Final reported FID: tools/clean_fid_test.py (clean-fid's own compute_fid against the test-split statistics).
* For checkpoint selection / hyperparameter tuning, prefer statistics of the training images (make_fid_stats.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_MU_KEYS = ("mu", "mean", "m", "mu_real")
_SIGMA_KEYS = ("sigma", "cov", "s", "sigma_real")


def load_stats(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load npz (mu, sigma) statistics. Tolerates slightly different key names."""
    d = np.load(path)
    mu = next((d[k] for k in _MU_KEYS if k in d.files), None)
    sigma = next((d[k] for k in _SIGMA_KEYS if k in d.files), None)
    if mu is None or sigma is None:
        raise KeyError(f"{path}: cannot find mu/sigma keys. Keys present: {d.files}")
    mu, sigma = np.asarray(mu, np.float64), np.asarray(sigma, np.float64)
    assert mu.shape == (2048,) and sigma.shape == (2048, 2048), (mu.shape, sigma.shape)
    return mu, sigma


def save_stats(path: str | Path, mu: np.ndarray, sigma: np.ndarray, **meta) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, mu=mu, sigma=sigma, **meta)  # same keys as clean-fid (mu, sigma)


def stats_from_features(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    feats = np.asarray(feats, np.float64)
    return feats.mean(axis=0), np.cov(feats, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    """Same formula as clean-fid's frechet_distance.
    (Reimplemented because newer SciPy removed the sqrtm(..., disp=False) argument clean-fid uses, which raises an error.)"""
    from scipy import linalg
    mu1, mu2 = np.atleast_1d(mu1).astype(np.float64), np.atleast_1d(mu2).astype(np.float64)
    sigma1, sigma2 = np.atleast_2d(sigma1).astype(np.float64), np.atleast_2d(sigma2).astype(np.float64)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"Imaginary component {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def extract_features(files: list[str | Path], device: str = "cuda", batch_size: int = 256,
                     num_workers: int = 8, description: str = "") -> np.ndarray:
    """Image file list -> Inception pool3 features [N, 2048] (clean-fid 'clean' mode)"""
    from cleanfid import fid
    dev = torch.device(device)
    model = fid.build_feature_extractor("clean", device=dev, use_dataparallel=False)
    return fid.get_files_features([str(f) for f in files], model=model, num_workers=num_workers,
                                  batch_size=batch_size, device=dev, mode="clean", description=description)


def fid_of_files(files: list[str | Path], ref_stats: str | Path, **kw) -> float:
    mu, sigma = stats_from_features(extract_features(files, **kw))
    return frechet_distance(mu, sigma, *load_stats(ref_stats))


# ---------------------------------------------------------------------------- in-memory images (FID during training)
class _ArrayResizeDataset(torch.utils.data.Dataset):
    """Apply the same preprocessing as clean-fid's ResizeDataset (PIL bicubic 299, float, 'clean' mode) to a uint8 array.
    PNG is lossless, so this matches measuring after saving to PNG."""

    def __init__(self, arr_nhwc: np.ndarray):
        from cleanfid.resize import build_resizer
        self.arr = arr_nhwc
        self.fn_resize = build_resizer("clean")

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        img = self.fn_resize(self.arr[i])                       # float32 [299,299,3], 0..255
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


_INCEPTION = {}


def inception_model(device):
    """clean-fid's standard Inception-v3 feature extractor, loaded once per device."""
    device = torch.device(device)
    if device not in _INCEPTION:
        from cleanfid import fid
        _INCEPTION[device] = fid.build_feature_extractor("clean", device=device, use_dataparallel=False)
    return _INCEPTION[device]


@torch.no_grad()
def inception_features(imgs_uint8: torch.Tensor, device="cuda", batch_size: int = 250, num_workers: int = 8) -> np.ndarray:
    """uint8 [N,3,H,W] -> Inception pool3 features [N,2048], same preprocessing as clean-fid on saved PNGs."""
    arr = imgs_uint8.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    loader = torch.utils.data.DataLoader(_ArrayResizeDataset(arr), batch_size=batch_size,
                                         shuffle=False, num_workers=num_workers)
    model = inception_model(device)
    return np.concatenate([model(b.to(device)).detach().cpu().numpy() for b in loader])


class FIDEvaluator:
    """Load the Inception model and reference statistics once, then compute FID of uint8 image tensors."""

    def __init__(self, ref_stats: list[str | Path], device: str = "cuda", batch_size: int = 250, num_workers: int = 8):
        self.device = torch.device(device)
        self.batch_size, self.num_workers = batch_size, num_workers
        paths = [Path(p) for p in ref_stats]
        if not paths[0].is_file():
            raise FileNotFoundError(f"{paths[0]} not found (the first reference selects the best checkpoint)")
        for p in paths[1:]:
            if not p.is_file():
                print(f"[fid] warning: {p} not found; skipping this reference")
        self.refs = {p.stem: load_stats(p) for p in paths if p.is_file()}

    def features(self, imgs_uint8: torch.Tensor) -> np.ndarray:
        return inception_features(imgs_uint8, self.device, self.batch_size, self.num_workers)

    def __call__(self, imgs_uint8: torch.Tensor) -> dict[str, float]:
        mu, sigma = stats_from_features(self.features(imgs_uint8))
        return {name: frechet_distance(mu, sigma, *ref) for name, ref in self.refs.items()}
