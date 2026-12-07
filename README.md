# Project 2 — Unconditional Face Generation (Latent VAE / Diffusion / Flow Matching)

128×128 FFHQ 얼굴 생성. 세 모델 모두 동결된 FLUX autoencoder의 16×16×16 latent 공간에서 학습합니다.
포함된 것: 환경/다운로드/latent 캐시/FID 도구 + **세 모델의 학습·생성 코드** (WandB 로깅, EMA, 주기적 FID, 체크포인트).

## 폴더 구조

```
project2/
├── train.py                    # 세 모델 공통 학습 (--config configs/{vae,diffusion,flow}.yaml)
├── sample.py                   # 체크포인트(EMA) -> 제출용 PNG (FID 10,000장 + 정성 20장)
├── configs/{vae,diffusion,flow}.yaml
├── models/
│   ├── layers.py               # timestep 임베딩, ResBlock, self-attention, up/down
│   ├── vae.py                  # Model 1: LatentVAE (conv encoder/decoder, z=32x4x4)       38.4M
│   ├── unet.py                 # Model 2: U-Net (192/384/384, attn 16·8·4)                66.1M
│   └── dit.py                  # Model 3: DiT (patch 2 → 64 tokens, adaLN-Zero, 512x10)   48.3M
├── methods/
│   ├── vae.py                  # β-VAE loss (+KL warm-up), z~N(0,I) → decoder 1회
│   ├── diffusion.py            # ε/v/x0 예측, cosine 등 schedule, Min-SNR, DDIM(η=0) / DPM-Solver++(2M)
│   └── flow.py                 # x_t=(1-t)x0+tε, v=ε-x0, uniform/logit-normal t, Euler / Heun
├── common/
│   ├── data.py                 # 고정 split (train 00000-59999 / test 60000-69999)
│   ├── ae.py                   # FluxAE(encode/decode), LatentNormalizer
│   ├── fid.py                  # clean-fid 특징 + Fréchet distance, 학습 중 메모리 내 FID
│   ├── budget.py               # 파라미터 상한 / NFE 카운터
│   ├── generate.py             # 고정 seed 노이즈 → 샘플링 → AE 디코딩
│   ├── ema.py  config.py  imageio.py
├── tools/
│   ├── verify_dataset.py  prepare_latents.py  make_fid_stats.py
│   ├── ae_recon_check.py  eval_fid.py
│   └── count_params.py         # 학습 전에 파라미터 수 / NFE 확인
├── scripts/setup_env.sh  scripts/download_data.sh
├── stats/                      # ← 과제에서 제공한 test FID 통계 파일을 여기에 넣으세요
├── data/  checkpoints/  cache/  runs/  outputs/   # 실행 중 생성 (git 제외)
```

## 받기 (서버)

```bash
git clone https://github.com/wshf253/multimodal_project2.git project2
cd project2
```

## 1일차 실행 순서 (프로젝트 루트에서)

```bash
# 0) 환경 (RTX PRO 6000 = Blackwell sm_120 → CUDA 12.8 빌드 PyTorch 필요)
bash scripts/setup_env.sh
source .venv/bin/activate

# 1) 다운로드: FLUX AE(약 160MB) + FFHQ 128x128 70,000장(약 2GB) + 무결성 검사
bash scripts/download_data.sh
python tools/verify_dataset.py --full

# 2) 학습 latent 캐시 + 정규화 통계 (몇 분)
python tools/prepare_latents.py
#    → cache/latents/{train_latents.pt, latent_stats.pt, latent_stats.json, preview_recon.png}
#    preview_recon.png 윗줄(원본)과 아랫줄(복원)이 거의 같아야 정상

# 3) 학습 이미지 60k 의 FID 통계 (튜닝/체크포인트 선택용)
python tools/make_fid_stats.py
#    → cache/fid_stats/ffhq_train60k_clean.npz

# 4) AE 재구성 기준선 (제공 test 통계를 stats/ 에 넣었다면 함께 지정)
python tools/ae_recon_check.py --ref_stats cache/fid_stats/ffhq_train60k_clean.npz stats/<제공_test_통계>.npz
```

### 다운로드가 실패할 때
- **FLUX AE 401/403**: `hf auth login`으로 Hugging Face 토큰을 등록한 뒤 다시 실행하세요.
  `hf` 명령이 없으면 `huggingface-cli download ...`로 바꿔 실행합니다.
- **FFHQ Google Drive quota**: 스크립트가 10분 간격으로 최대 5번 재시도합니다. 이미 받은 파일은 건너뛰므로
  `bash scripts/download_data.sh`를 다시 실행하면 이어받습니다.
- **AE 출처**: 과제 지정 [diffusers/FLUX.1-vae](https://huggingface.co/diffusers/FLUX.1-vae).
  이 코드는 과제 지정 출처인 `diffusers/FLUX.1-vae`를 `checkpoints/flux-vae/`에 받아 사용합니다.

## 학습

```bash
wandb login                                    # 처음 한 번 (로그인 없이 하려면 --set log.wandb_mode=offline)
python tools/count_params.py configs/*.yaml    # 파라미터 상한 / NFE 확인

# 한 GPU(96GB)에서 동시에 실행 (tmux 창을 나눠 띄우거나 nohup 사용)
nohup python train.py --config configs/flow.yaml      > logs_flow.txt 2>&1 &
nohup python train.py --config configs/diffusion.yaml > logs_diff.txt 2>&1 &

# VAE β 스윕 (실행 이름을 다르게)
for b in 0.25 0.5 1 2; do
  nohup python train.py --config configs/vae.yaml --name vae_b$b --set method.beta=$b > logs_vae_b$b.txt 2>&1 &
done
```

- 결과는 `runs/<name>/` 아래에 저장됩니다.
  - `config.yaml`: 실제로 쓴 설정
  - `metrics.jsonl`: 모든 로그 (보고서 그래프용)
  - `samples/step_*.png`: EMA 샘플 격자
  - `ckpt/latest.pt`: 이어하기용 전체 상태
  - `ckpt/best.pt`: FID가 가장 좋은 EMA 체크포인트
  - `ckpt/ema_*.pt`: 주기적 EMA 스냅샷
- **이어하기**는 자동입니다. 같은 명령을 다시 실행하면 `latest.pt`에서 이어서 학습하고, 같은 WandB run에 계속 기록합니다.
  처음부터 다시 하려면 `--resume none`을 붙입니다.
- **설정 덮어쓰기**: `--set train.lr=1e-4 model.depth=12 method.sampler=euler` 형식입니다.
- **WandB 기록 항목**
  - 학습: loss, grad norm, lr, epoch, EMA decay
  - 모델별: VAE는 recon/KL/β/active units, diffusion·flow는 MSE
  - 성능: it/s, GPU 메모리, 누적 학습 시간
  - 평가: 샘플 격자, `fid/<기준통계>`, 실제 측정한 NFE
- **FID 주기**: flow와 diffusion은 25k step마다, VAE는 10k step마다 EMA 모델로 10,000장을 생성해 측정합니다.
  best 체크포인트는 `eval.ref_stats`의 **첫 번째** 통계 기준으로 고릅니다. 기본값은 학습 통계입니다.

## 생성 (제출용)

```bash
python sample.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow \
    --ref_stats cache/fid_stats/ffhq_train60k_clean.npz stats/<제공_test_통계>.npz
# -> outputs/flow/fid/ (10,000장, seed 0), outputs/flow/qual/ (20장, 별도 seed), sample_meta.json

# 재학습 없이 샘플러만 바꿔 비교
python sample.py --ckpt runs/diffusion/ckpt/best.pt --out outputs/diffusion_dpm --set method.sampler=dpmpp_2m
python sample.py --ckpt runs/flow/ckpt/best.pt --out outputs/flow_euler50 --set method.sampler=euler method.steps=50
```
- 모든 샘플러는 초기 노이즈가 정해지면 결정적입니다. 같은 seed를 쓰면 배치 크기와 무관하게 같은 이미지가 나옵니다.
- NFE는 실제 forward 호출 수로 세며, 예산(50)을 넘으면 에러가 납니다.

## 학습 코드에서 latent 쓰는 법 (참고)

`train.py`가 내부에서 하는 일입니다.

```python
cache = torch.load("cache/latents/train_latents.pt")
norm = LatentNormalizer.load("cache/latents/latent_stats.pt")
x_all = norm.normalize(torch.cat([cache["h"], cache["h_flip"]]).float()).cuda()   # 120k, GPU에 통째로
```
생성 시에는 `x̂ → norm.denormalize → FluxAE.decode → uint8 PNG` 순서입니다.

## FID 측정

```bash
python tools/eval_fid.py --folder outputs/flow/fid10k \
    --ref_stats cache/fid_stats/ffhq_train60k_clean.npz stats/<제공_test_통계>.npz
```
- 튜닝과 체크포인트 선택에는 **학습 통계**를 쓰고, 보고서에 싣는 최종 수치는 **제공 test 통계와 제공 평가 스크립트**로 계산합니다.
- `scipy<1.16`으로 고정했습니다. 최신 SciPy에서는 clean-fid의 `frechet_distance`가 `sqrtm(disp=False)` 오류로 실패합니다.
  (`common/fid.py`의 구현은 SciPy 버전과 무관하게 clean-fid와 같은 값을 냅니다.)

## 예산 검사

```python
from common.budget import check_param_cap, NFECounter
check_param_cap(model, "flow")                   # 50M 초과 시 에러 (EMA 사본은 세지 않음)
with NFECounter(model, "flow") as c:             # forward 호출 수 > 50 이면 에러
    x0 = sampler(model, noise)
```

## 규정 메모
- 학습과 latent 정규화에는 학습 split(00000–59999)만 씁니다. test 이미지는 학습 데이터나 재구성 타깃으로 쓰지 않습니다.
- 데이터 증강은 학습 이미지에 한해 허용되므로, 좌우반전을 따로 인코딩해 캐시합니다.
- 사전학습 가중치는 제공된 AE와 FID용 Inception만 씁니다.
