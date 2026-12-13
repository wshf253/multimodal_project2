# Project 2 — Unconditional Face Generation (Latent VAE / Diffusion / Flow Matching)

128×128 FFHQ face generation. All three models are trained in the 16×16×16 latent space of the frozen FLUX autoencoder.
This repository contains environment setup, data download, latent caching and FID tools, plus **training and sampling code for all three models** (WandB logging, EMA, periodic FID, checkpoints).

## Layout

```
project2/
├── train.py                    # shared training script (--config configs/{vae,diffusion,flow}.yaml)
├── sample.py                   # checkpoint (EMA) -> submission PNGs (10,000 for FID + 20 qualitative)
├── configs/{tdvae_wide16,tdvae_wide16_xonly,tdvae,hvae,vae,diffusion,flow}.yaml   # tdvae_wide16 = final VAE; _xonly = ablation with q(eps|x) from x only (much worse); tdvae, hvae, vae = earlier VAEs
├── models/
│   ├── layers.py               # timestep embedding, ResBlock, self-attention, up/downsampling
│   ├── vae.py                  # Model 1 variant (earlier): plain VAE, z=32x4x4            38.4M
│   ├── hvae.py                 # Model 1 variant: multi-scale VAE, independent N(0,I) levels 46.4M
│   ├── tdvae.py                # Model 1 (final): top-down hierarchical VAE (ladder/VDVAE)  43.2M (wide16)
│   ├── unet.py                 # Model 2: U-Net (final widths 288/384/384, attn at 16·8·4) 74.1M
│   └── dit.py                  # Model 3: DiT (patch 2 → 64 tokens, adaLN-Zero, 512x10)   48.3M
├── methods/
│   ├── vae.py                  # β-VAE loss (+KL warm-up), z~N(0,I) → one decoder pass
│   ├── diffusion.py            # ε/v/x0 prediction, cosine etc. schedules, Min-SNR, DDIM(η=0) / DPM-Solver++(2M/3M)
│   └── flow.py                 # x_t=(1-t)x0+tε, v=ε-x0, uniform/logit-normal t, Euler / Heun
├── common/
│   ├── data.py                 # fixed split (train 00000-59999 / test 60000-69999)
│   ├── ae.py                   # FluxAE (encode/decode), LatentNormalizer
│   ├── ckpt.py                 # checkpoint (EMA) -> model + sampler, shared by sample.py and report tools
│   ├── fid.py                  # clean-fid features + Fréchet distance, in-memory FID during training
│   ├── budget.py               # parameter caps / NFE counter
│   ├── generate.py             # fixed-seed noise → sampling → AE decoding
│   ├── ema.py  config.py  imageio.py
├── tools/
│   ├── download_ffhq_thumbs.py # FFHQ thumbnails from the official Google Drive files, size + MD5 verified
│   ├── verify_dataset.py  prepare_latents.py  make_fid_stats.py
│   ├── clean_fid_test.py       # official FID: clean-fid vs statistics of the 10k test images
│   ├── ae_recon_check.py  eval_fid.py
│   ├── count_params.py         # check parameter count / NFE before training
│   ├── interpolate.py          # report: 8x10 interpolation grid per model
│   ├── nearest_neighbors.py    # report: generated samples beside their nearest training images
│   ├── sampler_sweep.py        # report: FID vs sampler / NFE (diffusion, flow)
│   ├── plot_curves.py          # report: loss / FID / VAE curves and sweep plots (PDF + PNG)
│   ├── report_summary.py       # report: settings-and-results table (markdown + LaTeX)
│   └── package_submission.py   # submission zips (iCampus + Google Drive) with count / format checks
├── scripts/setup_env.sh  scripts/download_data.sh
├── scripts/train_all.sh  scripts/train_vae_sweep.sh   # several runs in one job (shared: scripts/_jobs.sh)
├── pyproject.toml  uv.lock  .python-version   # uv project (Python 3.12, torch 2.11 + CUDA 12.8)
├── data/  checkpoints/  cache/  runs/  outputs/   # created at run time (git-ignored)
```

## Getting the code (server)

```bash
git clone https://github.com/wshf253/multimodal_project2.git project2
cd project2
```

## Environment (uv)

Dependencies are managed with [uv](https://docs.astral.sh/uv/). `uv.lock` pins every version, including
PyTorch 2.11.0 built for CUDA 12.8 (Blackwell / sm_120 support, NVIDIA driver ≥ 570).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv once, if missing
bash scripts/setup_env.sh                         # = uv sync --locked + a GPU / bf16 check
```

- Run everything through `uv run` (e.g. `uv run python train.py ...`), or `source .venv/bin/activate` first and use `python` directly.
- Add a package with `uv add <name>` and commit the updated `pyproject.toml` and `uv.lock`.
- If the server driver supports CUDA 13 and you want a newer PyTorch, change the index in `pyproject.toml`
  to `https://download.pytorch.org/whl/cu130`, relax the `torch<2.12` bound, and run `uv lock`.

## Data preparation (run from the project root)

```bash
# 1) Download: FLUX AE (~160 MB) + FFHQ 128x128, 70,000 images (~2 GB) + integrity check
bash scripts/download_data.sh
uv run python tools/verify_dataset.py --full

# 2) Cache training latents + normalization statistics (a few minutes)
uv run python tools/prepare_latents.py
#    → cache/latents/{train_latents.pt, latent_stats.pt, latent_stats.json, preview_recon.png}
#    In preview_recon.png the top row (originals) and bottom row (reconstructions) should look nearly identical

# 3) FID reference statistics
uv run python tools/make_fid_stats.py          # 60k training images  → cache/fid_stats/ffhq_train60k_clean.npz
uv run python tools/clean_fid_test.py make-stats   # 10k test images (60000-69999), built by clean-fid itself
#    → clean-fid custom stats "ffhq_test10k" + a copy at cache/fid_stats/ffhq_test10k_clean.npz

# 4) AE reconstruction baseline (FID against both references)
uv run python tools/ae_recon_check.py
```

### If a download fails
- **FLUX AE 401/403**: register a Hugging Face token with `uv run hf auth login` and run again.
- **Where FFHQ comes from**: the same source as NVIDIA's [download_ffhq.py](https://github.com/NVlabs/ffhq-dataset):
  the official Google Drive files listed in the official metadata JSON. That script's download loop no longer works
  with Google Drive (it fails with "Incorrect file size"), so `download_data.sh` fetches the JSON with `gdown` and the
  thumbnails with `tools/download_ffhq_thumbs.py`. Every file is checked against the size and MD5 in the JSON.
- **Already have the thumbnails** (e.g. the official `thumbnails128x128.zip`): extract it anywhere under `data/ffhq/` and run
  `bash scripts/download_data.sh`. Every PNG is checked against the official MD5 (byte-identical or identical pixels),
  moved into the expected layout `thumbnails128x128/NN000/NNNNN.png`, and only missing or mismatched files are
  downloaded. Extra copies are moved to `data/ffhq/_unused/`.
- **Metadata JSON fails**: download it in a browser from https://drive.google.com/file/d/16N0RV4fHI6joBuKbQAoG34V_cQk7vxSA,
  copy it to `data/ffhq/ffhq-dataset-v2.json`, and rerun the script (it checks the MD5).
- **Thumbnails fail or Drive rate-limits**: the downloader pauses and retries, and the script reruns it up to 6 times,
  10 minutes apart. Verified files are skipped, so rerunning `bash scripts/download_data.sh` resumes. Whatever Google
  Drive sent instead of a PNG is saved in `data/ffhq/drive_errors/` (`*.txt` has the status and page title).
- **AE source**: the course-specified [diffusers/FLUX.1-vae](https://huggingface.co/diffusers/FLUX.1-vae), downloaded to `checkpoints/flux-vae/`.

## Training

```bash
uv run wandb login                                    # once (to skip login, add --set log.wandb_mode=offline)
uv run python tools/count_params.py configs/*.yaml    # check parameter caps / NFE

# One run directly
uv run python train.py --config configs/flow.yaml

# Several runs at once on one GPU (one shell script per group of runs):
bash scripts/train_all.sh                  # flow + diffusion + VAE β sweep (0.25 0.5 1 2): 6 runs
bash scripts/train_all.sh flow diffusion   # a subset (flow, diffusion, vae)
bash scripts/train_vae_sweep.sh            # only the VAE β sweep; or choose β: train_vae_sweep.sh 0.5 1
```
- The scripts start every run in the background, wait for all of them, and return non-zero if any failed.
  Each run logs to `logs/<run name>.txt` (appended across restarts).
- Extra overrides for every run: `TRAIN_SET="log.wandb_mode=offline" bash scripts/train_all.sh`.
  A different β list for `train_all.sh`: `VAE_BETAS="0.5 1" bash scripts/train_all.sh vae`.
- **Stopping**: SIGTERM / Ctrl-C (or SIGUSR1) makes each run save `ckpt/latest.pt` at the next step and exit, so a
  job that hits its time limit loses nothing. Rerun the same command to resume; finished runs exit immediately.

- Outputs go to `runs/<name>/`:
  - `config.yaml`: the exact config used
  - `metrics.jsonl`: all logged metrics (for report plots)
  - `samples/step_*.png`: EMA sample grids
  - `ckpt/latest.pt`: full state for resuming
  - `ckpt/best.pt`: EMA checkpoint with the best FID
  - `ckpt/ema_*.pt`: periodic EMA snapshots
- **Resuming is automatic.** Rerunning the same command (or script) continues from `latest.pt` and keeps logging to the same WandB run.
  Add `--resume none` to start from scratch.
- **Config overrides**: `--set train.lr=1e-4 model.depth=12 method.sampler=euler`.
- **What WandB logs**
  - Training: loss, grad norm, lr, epoch, EMA decay
  - Per model: recon/KL/β/active units for the VAE, MSE for diffusion and flow
  - Performance: it/s, GPU memory, cumulative training time
  - Evaluation: sample grids, `fid/<reference stats>`, measured NFE
- **FID schedule**: every 25k steps for flow and diffusion, every 10k steps for the VAE, using 10,000 images from the EMA model.
  `best.pt` is chosen by the **first** entry of `eval.ref_stats`, the training statistics. The test statistics
  (second entry) are only logged, as `fid/ffhq_test10k_clean`, and skipped with a warning if they don't exist yet.

## Final models (reproduction)

| Model | Config (run name) | Params | best.pt | Sampler | NFE | FID (clean-fid, 10k test stats) |
|---|---|---|---|---|---|---|
| VAE | `configs/tdvae_wide16.yaml` (`tdvae_wide16_b0.2`) | 43.15M | step 200k | ε ~ N(0, I) → decoder, one pass | 1 | 66.04 |
| Diffusion | `configs/diffusion.yaml` (`diffusion_c288`) | 74.07M | step 100k | DPM-Solver++(2M), 25 steps | 25 | 22.64 |
| Flow matching | `configs/flow.yaml` (`flow`) | 48.25M | step 275k | Heun, 25 steps | 50 | 30.16 |

`best.pt` is the EMA checkpoint with the lowest training-time FID against the **training** statistics; samplers were
chosen with `tools/sampler_sweep.py`, also by the training statistics. The test statistics are used only to report.
Seeds: training 0, FID images 0, qualitative images 20261216, interpolation 2026 (all defaults of the scripts).

### A. Regenerate the submitted images from the submitted checkpoints (no dataset needed)

`<ID>-project2-ckpt.zip` holds, per model, the final checkpoint (`best.pt`: EMA weights + full config),
`sample_meta.json` (sampler, NFE and seeds of the submitted images) and `latent_stats.pt` (latent normalization).

```bash
bash scripts/setup_env.sh                                                     # environment (see "Environment")
uv run hf download diffusers/FLUX.1-vae --local-dir checkpoints/flux-vae      # the frozen AE only
unzip <ID>-project2-ckpt.zip -d submitted
uv run python sample.py --ckpt submitted/vae/best.pt --out outputs/vae
uv run python sample.py --ckpt submitted/diffusion/best.pt --out outputs/diffusion --set method.sampler=dpmpp_2m method.steps=25
uv run python sample.py --ckpt submitted/flow/best.pt --out outputs/flow
```
Each command writes `outputs/<model>/fid/` (10,000 PNGs, seed 0) and `outputs/<model>/qual/` (20 PNGs, seed
20261216), identical to the submitted images up to GPU numerics. The diffusion checkpoint stores the sampler used
during training (DDIM, 50 steps), so the final sampler is passed with `--set`; VAE and flow use their stored settings.
Computing FID additionally needs the test statistics (Data preparation, steps 1 and 3), then:
```bash
uv run python tools/clean_fid_test.py eval --folder outputs/vae/fid
uv run python tools/clean_fid_test.py eval --folder outputs/diffusion/fid
uv run python tools/clean_fid_test.py eval --folder outputs/flow/fid
```

### B. Train from scratch

After "Environment" and "Data preparation" (all four steps):
```bash
# 1. Train (one GPU each; resumes automatically if interrupted)
uv run python train.py --config configs/tdvae_wide16.yaml --name tdvae_wide16_b0.2
uv run python train.py --config configs/diffusion.yaml --name diffusion_c288
uv run python train.py --config configs/flow.yaml --name flow

# 2. 10,000 FID images + 20 qualitative images, then the official FID
uv run python sample.py --ckpt runs/tdvae_wide16_b0.2/ckpt/best.pt --out outputs/vae
uv run python sample.py --ckpt runs/diffusion_c288/ckpt/best.pt --out outputs/diffusion --set method.sampler=dpmpp_2m method.steps=25
uv run python sample.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow
uv run python tools/clean_fid_test.py eval --folder outputs/vae/fid
uv run python tools/clean_fid_test.py eval --folder outputs/diffusion/fid
uv run python tools/clean_fid_test.py eval --folder outputs/flow/fid

# 3. Report figures: 8x10 interpolation grids (same --set as sample.py for diffusion) and nearest neighbours
uv run python tools/interpolate.py --ckpt runs/tdvae_wide16_b0.2/ckpt/best.pt --out outputs/vae
uv run python tools/interpolate.py --ckpt runs/diffusion_c288/ckpt/best.pt --out outputs/diffusion --set method.sampler=dpmpp_2m method.steps=25
uv run python tools/interpolate.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow
uv run python tools/nearest_neighbors.py --samples outputs/vae/qual outputs/diffusion/qual outputs/flow/qual

# 4. Sampler sweeps (FID vs solver / steps) and the settings-and-results table
uv run python tools/sampler_sweep.py --ckpt runs/diffusion_c288/ckpt/best.pt --out outputs/diffusion --grid "method.sampler=ddim method.steps=50" "method.sampler=dpmpp_2m method.steps=20" "method.sampler=dpmpp_2m method.steps=25" "method.sampler=dpmpp_2m method.steps=30" "method.sampler=dpmpp_2m method.steps=40"
uv run python tools/sampler_sweep.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow
uv run python tools/report_summary.py --runs runs/tdvae_wide16_b0.2 runs/diffusion_c288 runs/flow --out report

# 5. Submission zips (checks image counts / format and that the images come from these checkpoints)
uv run python tools/package_submission.py --id <ID> --report report/report.pdf --vae runs/tdvae_wide16_b0.2/ckpt/best.pt --diffusion runs/diffusion_c288/ckpt/best.pt --flow runs/flow/ckpt/best.pt
```
- Ablation runs used `--set` on these configs, e.g. the 66M diffusion U-Net without dropout:
  `--set model.channels=null model.dropout=0.0 train.lr=1.0e-4 train.lr_schedule=constant train.max_steps=250000`;
  VAE variants: `configs/tdvae.yaml --set method.beta=0.1` and the like (see the config headers).

## Sampling and report tools (details)

- `sample.py` writes `fid/` (10,000 images, seed 0), `qual/` (20 images, separate seed), `sample_meta.json` and
  `qual_grid.png` (the 20 qualitative images as a 4x5 grid for the report; kept outside `qual/`). Add
  `--ref_stats cache/fid_stats/ffhq_train60k_clean.npz cache/fid_stats/ffhq_test10k_clean.npz` to print FID right away.
- Every sampler is deterministic given its initial noise. The same seed gives the same images regardless of batch size.
- NFE is counted from actual forward calls; exceeding the budget (50) raises an error.
- **Interpolation**: each row slerps between two fixed-seed draws of the model's input noise (VAE prior z; initial
  noise latent for diffusion and flow) over 10 evenly spaced α, then runs the model's normal deterministic sampler.
  `--mode lerp` gives the linear version for comparison. The `how` field of the meta file is a ready description.
- **Nearest neighbors**: the first 8 qualitative images (no picking), searched over all 60k training images in both
  orientations (training used flips; mirrored matches are marked `(m)`). `*_closest.png` shows the 8 of the 10k
  FID images that are closest to any training image, and the JSON compares the generated images' distances with
  training images' leave-one-out distances, which is the memorization check for the report. The first run caches
  the training images and their Inception features in `cache/nn/` (about 3.5 GB).
- **Sampler sweep**: all settings share the same initial noise. Pick by the training-stats FID (first column); the
  test-stats FID is only reported.
- **Curves**: `tools/plot_curves.py --runs <run dirs>` draws loss / FID curves from `metrics.jsonl` (the same numbers
  WandB shows). Outputs under `report/figs/` and `report/summary.*` are git-ignored.

## Using the latents (reference)

This is what `train.py` does internally:

```python
cache = torch.load("cache/latents/train_latents.pt")
norm = LatentNormalizer.load("cache/latents/latent_stats.pt")
x_all = norm.normalize(torch.cat([cache["h"], cache["h_flip"]]).float()).cuda()   # 120k latents, kept on the GPU
```
Generation goes `x̂ → norm.denormalize → FluxAE.decode → uint8 PNG`.

## Measuring FID

**Reported numbers** come from clean-fid's own evaluation (`fid.compute_fid`, mode `clean`) with the statistics of
the 10,000 test images (files 60000–69999) as the reference:

```bash
uv run python tools/clean_fid_test.py eval --folder outputs/flow/fid
# -> checks 10,000 × 128x128 RGB PNG, prints the FID, writes outputs/flow/clean_fid_test_fid.json
```

For tuning and quick checks, `tools/eval_fid.py` reports FID against any number of references in one feature pass:

```bash
uv run python tools/eval_fid.py --folder outputs/flow/fid \
    --ref_stats cache/fid_stats/ffhq_train60k_clean.npz cache/fid_stats/ffhq_test10k_clean.npz
```
- Use the **training statistics** for tuning and checkpoint selection. The test statistics are only used to report numbers.
- The in-training FID, `sample.py --ref_stats` and `eval_fid.py` use the same clean-fid feature extractor and resize, so their
  test-reference numbers match `clean_fid_test.py eval` on the same images (checked on a 10k-image folder).
- The test images are read only to compute the reference statistics; they are never used for training.
- If the environment is rebuilt (`.venv` deleted), `clean_fid_test.py eval` restores clean-fid's copy of the statistics from
  `cache/fid_stats/ffhq_test10k_clean.npz`.
- `scipy<1.16` is pinned (scipy 1.15.3 in `uv.lock`): with newer SciPy, clean-fid's `frechet_distance` fails on `sqrtm(disp=False)`.
  (The implementation in `common/fid.py` gives the same values as clean-fid on any SciPy version.)

## Budget checks

```python
from common.budget import check_param_cap, NFECounter
check_param_cap(model, "flow")                   # raises above 50M (the EMA copy is not counted)
with NFECounter(model, "flow") as c:             # raises if forward calls > 50
    x0 = sampler(model, noise)
```

## Rule notes
- Only the training split (00000–59999) is used for training and latent normalization. Test images (60000–69999) are used only for the FID reference statistics, never as training data or reconstruction targets.
- Augmentation is allowed on training images only; horizontally flipped images are encoded and cached separately.
- The only pretrained weights used are the provided AE and the Inception network for FID.
