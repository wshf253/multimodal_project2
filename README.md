# Project 2 — Unconditional Face Generation (Latent VAE / Diffusion / Flow Matching)

128×128 FFHQ face generation. All three models are trained in the 16×16×16 latent space of the frozen FLUX autoencoder.
This repository contains environment setup, data download, latent caching and FID tools, plus **training and sampling code for all three models** (WandB logging, EMA, periodic FID, checkpoints).

## Layout

```
project2/
├── train.py                    # shared training script (--config configs/{vae,diffusion,flow}.yaml)
├── sample.py                   # checkpoint (EMA) -> submission PNGs (10,000 for FID + 20 qualitative)
├── configs/{vae,diffusion,flow}.yaml
├── models/
│   ├── layers.py               # timestep embedding, ResBlock, self-attention, up/downsampling
│   ├── vae.py                  # Model 1: LatentVAE (conv encoder/decoder, z=32x4x4)       38.4M
│   ├── unet.py                 # Model 2: U-Net (192/384/384, attn at 16·8·4)             66.1M
│   └── dit.py                  # Model 3: DiT (patch 2 → 64 tokens, adaLN-Zero, 512x10)   48.3M
├── methods/
│   ├── vae.py                  # β-VAE loss (+KL warm-up), z~N(0,I) → one decoder pass
│   ├── diffusion.py            # ε/v/x0 prediction, cosine etc. schedules, Min-SNR, DDIM(η=0) / DPM-Solver++(2M)
│   └── flow.py                 # x_t=(1-t)x0+tε, v=ε-x0, uniform/logit-normal t, Euler / Heun
├── common/
│   ├── data.py                 # fixed split (train 00000-59999 / test 60000-69999)
│   ├── ae.py                   # FluxAE (encode/decode), LatentNormalizer
│   ├── fid.py                  # clean-fid features + Fréchet distance, in-memory FID during training
│   ├── budget.py               # parameter caps / NFE counter
│   ├── generate.py             # fixed-seed noise → sampling → AE decoding
│   ├── ema.py  config.py  imageio.py
├── tools/
│   ├── verify_dataset.py  prepare_latents.py  make_fid_stats.py
│   ├── ae_recon_check.py  eval_fid.py
│   └── count_params.py         # check parameter count / NFE before training
├── scripts/setup_env.sh  scripts/download_data.sh
├── stats/                      # ← put the course-provided test FID statistics here
├── data/  checkpoints/  cache/  runs/  outputs/   # created at run time (git-ignored)
```

## Getting the code (server)

```bash
git clone https://github.com/wshf253/multimodal_project2.git project2
cd project2
```

## Setup and data preparation (run from the project root)

```bash
# 0) Environment (RTX PRO 6000 = Blackwell sm_120 → needs a CUDA 12.8 build of PyTorch)
bash scripts/setup_env.sh
source .venv/bin/activate

# 1) Download: FLUX AE (~160 MB) + FFHQ 128x128, 70,000 images (~2 GB) + integrity check
bash scripts/download_data.sh
python tools/verify_dataset.py --full

# 2) Cache training latents + normalization statistics (a few minutes)
python tools/prepare_latents.py
#    → cache/latents/{train_latents.pt, latent_stats.pt, latent_stats.json, preview_recon.png}
#    In preview_recon.png the top row (originals) and bottom row (reconstructions) should look nearly identical

# 3) FID statistics of the 60k training images (for tuning / checkpoint selection)
python tools/make_fid_stats.py
#    → cache/fid_stats/ffhq_train60k_clean.npz

# 4) AE reconstruction baseline (add the provided test statistics if they are in stats/)
python tools/ae_recon_check.py --ref_stats cache/fid_stats/ffhq_train60k_clean.npz stats/<provided_test_stats>.npz
```

### If a download fails
- **FLUX AE 401/403**: register a Hugging Face token with `hf auth login` and run again.
  If the `hf` command is missing, use `huggingface-cli download ...` instead.
- **FFHQ Google Drive quota**: the script retries up to 5 times, 10 minutes apart. Files already downloaded are skipped,
  so rerunning `bash scripts/download_data.sh` resumes the download.
- **AE source**: the course-specified [diffusers/FLUX.1-vae](https://huggingface.co/diffusers/FLUX.1-vae), downloaded to `checkpoints/flux-vae/`.

## Training

```bash
wandb login                                    # once (to skip login, add --set log.wandb_mode=offline)
python tools/count_params.py configs/*.yaml    # check parameter caps / NFE

# Run concurrently on one GPU (96 GB) — split tmux panes or use nohup
nohup python train.py --config configs/flow.yaml      > logs_flow.txt 2>&1 &
nohup python train.py --config configs/diffusion.yaml > logs_diff.txt 2>&1 &

# VAE β sweep (use a different run name for each)
for b in 0.25 0.5 1 2; do
  nohup python train.py --config configs/vae.yaml --name vae_b$b --set method.beta=$b > logs_vae_b$b.txt 2>&1 &
done
```

- Outputs go to `runs/<name>/`:
  - `config.yaml`: the exact config used
  - `metrics.jsonl`: all logged metrics (for report plots)
  - `samples/step_*.png`: EMA sample grids
  - `ckpt/latest.pt`: full state for resuming
  - `ckpt/best.pt`: EMA checkpoint with the best FID
  - `ckpt/ema_*.pt`: periodic EMA snapshots
- **Resuming is automatic.** Rerunning the same command continues from `latest.pt` and keeps logging to the same WandB run.
  Add `--resume none` to start from scratch.
- **Config overrides**: `--set train.lr=1e-4 model.depth=12 method.sampler=euler`.
- **What WandB logs**
  - Training: loss, grad norm, lr, epoch, EMA decay
  - Per model: recon/KL/β/active units for the VAE, MSE for diffusion and flow
  - Performance: it/s, GPU memory, cumulative training time
  - Evaluation: sample grids, `fid/<reference stats>`, measured NFE
- **FID schedule**: every 25k steps for flow and diffusion, every 10k steps for the VAE, using 10,000 images from the EMA model.
  `best.pt` is chosen by the **first** entry of `eval.ref_stats`, which defaults to the training statistics.

## Sampling (submission)

```bash
python sample.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow \
    --ref_stats cache/fid_stats/ffhq_train60k_clean.npz stats/<provided_test_stats>.npz
# -> outputs/flow/fid/ (10,000 images, seed 0), outputs/flow/qual/ (20 images, separate seed), sample_meta.json

# Compare samplers without retraining
python sample.py --ckpt runs/diffusion/ckpt/best.pt --out outputs/diffusion_dpm --set method.sampler=dpmpp_2m
python sample.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow_euler50 --set method.sampler=euler method.steps=50
```
- Every sampler is deterministic given its initial noise. The same seed gives the same images regardless of batch size.
- NFE is counted from actual forward calls; exceeding the budget (50) raises an error.

## Using the latents (reference)

This is what `train.py` does internally:

```python
cache = torch.load("cache/latents/train_latents.pt")
norm = LatentNormalizer.load("cache/latents/latent_stats.pt")
x_all = norm.normalize(torch.cat([cache["h"], cache["h_flip"]]).float()).cuda()   # 120k latents, kept on the GPU
```
Generation goes `x̂ → norm.denormalize → FluxAE.decode → uint8 PNG`.

## Measuring FID

```bash
python tools/eval_fid.py --folder outputs/flow/fid \
    --ref_stats cache/fid_stats/ffhq_train60k_clean.npz stats/<provided_test_stats>.npz
```
- Use the **training statistics** for tuning and checkpoint selection; compute the final reported numbers with the
  **provided test statistics and the provided evaluation script**.
- `scipy<1.16` is pinned: with newer SciPy, clean-fid's `frechet_distance` fails on `sqrtm(disp=False)`.
  (The implementation in `common/fid.py` gives the same values as clean-fid on any SciPy version.)

## Budget checks

```python
from common.budget import check_param_cap, NFECounter
check_param_cap(model, "flow")                   # raises above 50M (the EMA copy is not counted)
with NFECounter(model, "flow") as c:             # raises if forward calls > 50
    x0 = sampler(model, noise)
```

## Rule notes
- Only the training split (00000–59999) is used for training and latent normalization. Test images are never used as training data or reconstruction targets.
- Augmentation is allowed on training images only; horizontally flipped images are encoded and cached separately.
- The only pretrained weights used are the provided AE and the Inception network for FID.
