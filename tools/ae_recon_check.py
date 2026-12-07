"""AE 재구성 상한(FID 하한) 측정 — 보고서의 기준선 표에 사용.

학습 이미지 N장(기본 10,000, seed 고정 무작위)에 대해
  (a) 실제 학습 이미지 자체의 FID       -> 표본 수 10k 에서의 '진짜 데이터' 기준선
  (b) 캐시 latent -> 정규화 -> 역정규화 -> AE 디코딩 이미지의 FID  -> 생성 모델이 도달할 수 있는 대략적 하한
을 각 기준 통계(학습 통계, 제공 test 통계)에 대해 계산합니다.
※ 테스트 이미지는 재구성 대상으로 쓰지 않습니다(과제 규정). 학습 이미지만 재구성합니다.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
from tqdm import tqdm

from common.ae import FluxAE, LatentNormalizer
from common.data import load_png_uint8, split_files
from common.fid import extract_features, frechet_distance, load_stats, stats_from_features
from common.imageio import save_uint8_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/ffhq/thumbnails128x128")
    ap.add_argument("--ae", default="checkpoints/flux-vae")
    ap.add_argument("--latents", default="cache/latents/train_latents.pt")
    ap.add_argument("--latent_stats", default="cache/latents/latent_stats.pt")
    ap.add_argument("--ref_stats", nargs="+", default=["cache/fid_stats/ffhq_train60k_clean.npz"])
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/ae_recon")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    files = split_files(args.data_root, "train")
    cache = torch.load(args.latents, map_location="cpu")
    assert torch.equal(cache["file_idx"], torch.arange(len(cache["file_idx"]))), "캐시 순서가 파일 번호와 다릅니다."
    g = torch.Generator().manual_seed(args.seed)
    sel = torch.randperm(len(cache["h"]), generator=g)[: args.n].sort().values

    ae = FluxAE(args.ae, device=args.device)
    norm = LatentNormalizer.load(args.latent_stats)
    out = Path(args.out)
    rec_dir = out / "recon"
    se, cnt = 0.0, 0
    for s in tqdm(range(0, len(sel), args.batch_size), desc="decode"):
        ids = sel[s:s + args.batch_size]
        h = cache["h"][ids].float()
        x = norm.normalize(h)                                  # 생성 모델이 보는 공간
        y = ae.decode(norm.denormalize(x)).cpu()               # 생성 시와 동일한 경로
        save_uint8_batch(y, rec_dir, start_idx=s)
        ref = torch.stack([load_png_uint8(files[i]) for i in ids.tolist()])
        se += ((y.float() - ref.float()) ** 2).sum().item()
        cnt += y.numel()
    mse = se / cnt
    psnr = 10 * torch.log10(torch.tensor(255.0 ** 2 / mse)).item()
    print(f"재구성 픽셀 MSE {mse:.2f}, PSNR {psnr:.2f} dB")

    real_files = [files[i] for i in sel.tolist()]
    rec_files = sorted(rec_dir.glob("*.png"))
    feats = {"real_train": extract_features(real_files, device=args.device, description="real "),
             "ae_recon": extract_features(rec_files, device=args.device, description="recon ")}
    result = {"n": len(sel), "seed": args.seed, "recon_psnr_db": psnr, "recon_mse": mse, "fid": {}}
    for name, f in feats.items():
        mu, sigma = stats_from_features(f)
        for ref in args.ref_stats:
            v = frechet_distance(mu, sigma, *load_stats(ref))
            result["fid"][f"{name}__vs__{Path(ref).name}"] = v
            print(f"FID {name:10s} vs {Path(ref).name}: {v:.3f}")
    (out / "ae_recon_check.json").write_text(json.dumps(result, indent=2))
    print(f"저장: {out}/ae_recon_check.json")


if __name__ == "__main__":
    main()
