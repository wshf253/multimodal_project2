#!/usr/bin/env bash
# VAE β sweep: one run per β, all at once on the job's GPU (runs/vae_b<β>, logs/vae_b<β>.txt).
#
#   bash scripts/train_vae_sweep.sh              # β = 0.25 0.5 1 2
#   bash scripts/train_vae_sweep.sh 0.5 1        # only these β values
#   TRAIN_SET="log.wandb_mode=offline" bash scripts/train_vae_sweep.sh   # extra overrides for every run
#
# Launch it through the server's job command, e.g.  lab-run bash scripts/train_vae_sweep.sh
# The script returns when every run has finished. Rerunning it resumes unfinished runs.
cd "$(dirname "$0")/.." || exit 1
source scripts/_jobs.sh

betas=("$@")
[ ${#betas[@]} -eq 0 ] && betas=(0.25 0.5 1 2)

sync_env
for b in "${betas[@]}"; do
    train "vae_b$b" configs/vae.yaml "method.beta=$b"
done
wait_all
