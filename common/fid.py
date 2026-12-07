"""clean-fid 기반 FID 유틸 (개발/체크포인트 선택용).

* 특징 추출은 clean-fid 의 표준 Inception-v3 ('clean' 모드)를 그대로 사용합니다.
* 최종 보고 FID 는 과제에서 제공한 평가 스크립트 + 제공 test 통계로 다시 계산하세요.
* 체크포인트 선택/하이퍼파라미터 튜닝에는 학습 이미지로 만든 통계(make_fid_stats.py)를 쓰는 것을 권장합니다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_MU_KEYS = ("mu", "mean", "m", "mu_real")
_SIGMA_KEYS = ("sigma", "cov", "s", "sigma_real")


def load_stats(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """npz(mu, sigma) 통계 로드. 키 이름이 조금 달라도 찾아 봅니다."""
    d = np.load(path)
    mu = next((d[k] for k in _MU_KEYS if k in d.files), None)
    sigma = next((d[k] for k in _SIGMA_KEYS if k in d.files), None)
    if mu is None or sigma is None:
        raise KeyError(f"{path}: mu/sigma 키를 찾을 수 없습니다. 들어 있는 키: {d.files}")
    mu, sigma = np.asarray(mu, np.float64), np.asarray(sigma, np.float64)
    assert mu.shape == (2048,) and sigma.shape == (2048, 2048), (mu.shape, sigma.shape)
    return mu, sigma


def save_stats(path: str | Path, mu: np.ndarray, sigma: np.ndarray, **meta) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, mu=mu, sigma=sigma, **meta)  # clean-fid 와 같은 키(mu, sigma)


def stats_from_features(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    feats = np.asarray(feats, np.float64)
    return feats.mean(axis=0), np.cov(feats, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    """clean-fid 의 frechet_distance 와 같은 수식.
    (최신 SciPy 에서는 clean-fid 가 쓰는 sqrtm(..., disp=False) 인자가 없어져 에러가 나므로 직접 구현)"""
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
    """이미지 파일 목록 -> Inception pool3 특징 [N, 2048] (clean-fid 'clean' 모드)"""
    from cleanfid import fid
    dev = torch.device(device)
    model = fid.build_feature_extractor("clean", device=dev, use_dataparallel=False)
    return fid.get_files_features([str(f) for f in files], model=model, num_workers=num_workers,
                                  batch_size=batch_size, device=dev, mode="clean", description=description)


def fid_of_files(files: list[str | Path], ref_stats: str | Path, **kw) -> float:
    mu, sigma = stats_from_features(extract_features(files, **kw))
    return frechet_distance(mu, sigma, *load_stats(ref_stats))


# ---------------------------------------------------------------------------- 메모리 내 이미지용 (학습 중 FID)
class _ArrayResizeDataset(torch.utils.data.Dataset):
    """clean-fid ResizeDataset 과 같은 전처리(PIL bicubic 299, float, 'clean' 모드)를 uint8 배열에 적용.
    PNG 는 무손실이므로 PNG 로 저장 후 측정한 값과 동일합니다."""

    def __init__(self, arr_nhwc: np.ndarray):
        from cleanfid.resize import build_resizer
        self.arr = arr_nhwc
        self.fn_resize = build_resizer("clean")

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        img = self.fn_resize(self.arr[i])                       # float32 [299,299,3], 0..255
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


class FIDEvaluator:
    """Inception 모델과 기준 통계를 한 번만 로드해 두고, uint8 이미지 텐서의 FID 를 계산."""

    def __init__(self, ref_stats: list[str | Path], device: str = "cuda", batch_size: int = 250, num_workers: int = 8):
        self.device = torch.device(device)
        self.batch_size, self.num_workers = batch_size, num_workers
        self.refs = {Path(p).stem: load_stats(p) for p in ref_stats}
        self._model = None

    def _inception(self):
        if self._model is None:
            from cleanfid import fid
            self._model = fid.build_feature_extractor("clean", device=self.device, use_dataparallel=False)
        return self._model

    @torch.no_grad()
    def features(self, imgs_uint8: torch.Tensor) -> np.ndarray:
        arr = imgs_uint8.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        loader = torch.utils.data.DataLoader(_ArrayResizeDataset(arr), batch_size=self.batch_size,
                                             shuffle=False, num_workers=self.num_workers)
        model = self._inception()
        feats = [model(b.to(self.device)).detach().cpu().numpy() for b in loader]
        return np.concatenate(feats)

    def __call__(self, imgs_uint8: torch.Tensor) -> dict[str, float]:
        mu, sigma = stats_from_features(self.features(imgs_uint8))
        return {name: frechet_distance(mu, sigma, *ref) for name, ref in self.refs.items()}
