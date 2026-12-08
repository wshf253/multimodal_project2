#!/usr/bin/env bash
# Every run on one GPU at once: flow + diffusion + the VAE β sweep (6 runs).
#
#   bash scripts/train_all.sh                    # flow, diffusion, vae_b0.25 vae_b0.5 vae_b1 vae_b2
#   bash scripts/train_all.sh flow diffusion     # only some of: flow diffusion vae
#   VAE_BETAS="0.5 1" bash scripts/train_all.sh  # a different β list
#   TRAIN_SET="log.wandb_mode=offline" bash scripts/train_all.sh   # extra overrides for every run
#
# Launch it through the server's job command, e.g.  lab-run bash scripts/train_all.sh
# The script returns when every run has finished (the VAEs finish hours before the other two).
# Rerunning it resumes unfinished runs and restarts nothing that is already done.
cd "$(dirname "$0")/.." || exit 1
source scripts/_jobs.sh

models=("$@")
[ ${#models[@]} -eq 0 ] && models=(flow diffusion vae)

sync_env
for m in "${models[@]}"; do
    case "$m" in
        flow|diffusion) train "$m" "configs/$m.yaml" ;;
        vae) for b in ${VAE_BETAS:-0.25 0.5 1 2}; do train "vae_b$b" configs/vae.yaml "method.beta=$b"; done ;;
        *) echo "unknown model '$m' (use flow, diffusion, vae)"; exit 1 ;;
    esac
done
wait_all
