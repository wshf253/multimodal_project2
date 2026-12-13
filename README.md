# Project 2 — Unconditional Face Generation (Latent VAE / Diffusion / Flow Matching)

128×128 FFHQ face generation with three models trained in the 16×16×16 latent space of the frozen FLUX autoencoder,
in one codebase (`train.py` / `sample.py` + one config per model).

| Model | Config (run name) | Params | Checkpoint | Sampler | NFE | FID (clean-fid, 10k test) |
|---|---|---|---|---|---|---|
| VAE | `configs/tdvae_wide16.yaml` (`tdvae_wide16_b0.2`) | 43.15M | step 200k | z ~ N(0, I) → decoder | 1 | 66.04 |
| Diffusion | `configs/diffusion.yaml` (`diffusion_c288`) | 74.07M | step 100k | DPM-Solver++(2M), 25 steps | 25 | 22.64 |
| Flow matching | `configs/flow.yaml` (`flow`) | 48.25M | step 275k | Heun, 25 steps | 50 | 30.16 |

Checkpoints and samplers were chosen by FID against the **training** images; the test images are used only for the
reported FID. Seeds: training 0, FID images 0, qualitative images 20261216, interpolation 2026 (script defaults).

## 1. Setup

```bash
git clone https://github.com/wshf253/multimodal_project2.git project2
cd project2
curl -LsSf https://astral.sh/uv/install.sh | sh   # uv, if missing
bash scripts/setup_env.sh                         # uv sync --locked (Python 3.12, PyTorch 2.11 + CUDA 12.8) + GPU check
```

## 2. Regenerate the submitted images from the submitted checkpoints

No dataset is needed. `<ID>-project2-ckpt.zip` holds, for each model, `best.pt` (EMA weights + config),
`sample_meta.json` (sampler, NFE, seeds) and `latent_stats.pt` (latent normalization).

```bash
uv run hf download diffusers/FLUX.1-vae --local-dir checkpoints/flux-vae   # frozen AE (~160 MB)
unzip <ID>-project2-ckpt.zip -d submitted
uv run python sample.py --ckpt submitted/vae/best.pt --out outputs/vae
uv run python sample.py --ckpt submitted/diffusion/best.pt --out outputs/diffusion --set method.sampler=dpmpp_2m method.steps=25
uv run python sample.py --ckpt submitted/flow/best.pt --out outputs/flow
```
Each command writes `outputs/<model>/fid/` (10,000 PNGs) and `outputs/<model>/qual/` (20 PNGs). The diffusion
checkpoint stores its training-time sampler (DDIM 50), so the final sampler is given with `--set`.
To compute FID, build the test statistics first (step 3a), then:
```bash
uv run python tools/clean_fid_test.py eval --folder outputs/vae/fid
uv run python tools/clean_fid_test.py eval --folder outputs/diffusion/fid
uv run python tools/clean_fid_test.py eval --folder outputs/flow/fid
```

## 3. Train from scratch

### a. Data (FLUX AE + FFHQ 128×128, latents, FID statistics)

```bash
bash scripts/download_data.sh                      # FLUX AE + 70,000 FFHQ thumbnails (~2 GB), MD5-verified
uv run python tools/prepare_latents.py             # train latents (00000-59999 + flips) and normalization stats
uv run python tools/make_fid_stats.py              # FID statistics of the 60k training images (model selection)
uv run python tools/clean_fid_test.py make-stats   # FID statistics of the 10k test images (60000-69999, reporting)
```
If the AE download returns 401/403, run `uv run hf auth login` first. Rerunning `download_data.sh` resumes.

### b. Train (one GPU each)

```bash
uv run wandb login                                 # or add --set log.wandb_mode=offline to train.py
uv run python train.py --config configs/tdvae_wide16.yaml --name tdvae_wide16_b0.2
uv run python train.py --config configs/diffusion.yaml --name diffusion_c288
uv run python train.py --config configs/flow.yaml --name flow
```
Runs write to `runs/<name>/` (`ckpt/best.pt` = EMA checkpoint with the best training-set FID). An interrupted run
resumes when the same command is run again. Parameter caps and the 50-NFE limit are checked automatically.

### c. Sample and evaluate

```bash
uv run python sample.py --ckpt runs/tdvae_wide16_b0.2/ckpt/best.pt --out outputs/vae
uv run python sample.py --ckpt runs/diffusion_c288/ckpt/best.pt --out outputs/diffusion --set method.sampler=dpmpp_2m method.steps=25
uv run python sample.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow
uv run python tools/clean_fid_test.py eval --folder outputs/vae/fid
uv run python tools/clean_fid_test.py eval --folder outputs/diffusion/fid
uv run python tools/clean_fid_test.py eval --folder outputs/flow/fid
```

### d. Report figures (interpolation and nearest neighbours)

```bash
uv run python tools/interpolate.py --ckpt runs/tdvae_wide16_b0.2/ckpt/best.pt --out outputs/vae
uv run python tools/interpolate.py --ckpt runs/diffusion_c288/ckpt/best.pt --out outputs/diffusion --set method.sampler=dpmpp_2m method.steps=25
uv run python tools/interpolate.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow
uv run python tools/nearest_neighbors.py --samples outputs/vae/qual outputs/diffusion/qual outputs/flow/qual
```
`interp_8x10.png`: each row slerps between two fixed-seed noise inputs. `nn_inception.png`: the first 8 qualitative
images beside their 5 nearest training images (Inception features, original and mirrored).

## Code layout

```
train.py  sample.py            shared training / sampling scripts
configs/                       tdvae_wide16 (final VAE), diffusion, flow; tdvae, hvae, vae, tdvae_wide16_xonly = ablations
models/                        tdvae.py (VAE), unet.py (diffusion), dit.py (flow); vae.py, hvae.py = earlier VAEs
methods/                       vae.py (β-VAE loss), diffusion.py (v-pred, Min-SNR, DDIM / DPM-Solver++), flow.py (Euler / Heun)
common/                        data split, FLUX AE + latent normalization, FID, EMA, parameter / NFE budget checks
tools/                         data preparation, FID, interpolation, nearest neighbours, sampler sweeps, packaging
```

Rules: only files 00000–59999 are used for training and latent normalization; the test files 60000–69999 are used
only for the FID reference statistics. The only pretrained weights are the provided FLUX AE and the Inception network.
