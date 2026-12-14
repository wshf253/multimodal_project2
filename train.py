"""Shared training script for all three models.

    python train.py --config configs/flow.yaml                       # saves to runs/flow/, resumes automatically
    python train.py --config configs/vae.yaml --name vae_b0.5 --set method.beta=0.5
    python train.py --config configs/diffusion.yaml --resume none     # start from scratch

Features: all training latents on the GPU with in-memory batch sampling, bf16 autocast, torch.compile, AdamW + warmup (+cosine),
grad clipping, EMA, WandB/metrics.jsonl logging, periodic sample grids, periodic FID (EMA, 10k), best/latest/snapshot checkpoints,
automatic parameter-cap and NFE-budget checks.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
import uuid
from pathlib import Path

import torch

from common.ae import FluxAE, LatentNormalizer
from common.budget import NFE_CAPS, check_param_cap
from common.config import dump_config, load_config
from common.ema import EMA
from common.fid import FIDEvaluator
from common.generate import decode_to_uint8, generate_latents, make_noise
from common.imageio import save_grid
from methods import build_method
from methods.base import autocast
from models import build_model


def lr_lambda(tc: dict):
    warm, total = int(tc.get("lr_warmup", 0)), int(tc["max_steps"])
    sched, min_ratio = tc.get("lr_schedule", "constant"), float(tc.get("lr_min_ratio", 0.0))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        if sched == "constant":
            return 1.0
        if sched == "wsd":   # warmup-stable-decay: constant, then linear decay to min_ratio over the last lr_decay_steps
            decay = int(tc.get("lr_decay_steps", 0))
            start = total - decay
            if decay <= 0 or step < start:
                return 1.0
            return 1.0 - (1.0 - min_ratio) * min(1.0, (step - start) / decay)
        prog = min(1.0, (step - warm) / max(1, total - warm))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


class GPUBatchSampler:
    """Draw index batches on the GPU from per-epoch random permutations (no DataLoader needed)"""

    def __init__(self, n: int, batch_size: int, device, seed: int):
        self.n, self.bs, self.device = n, batch_size, device
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.perm, self.pos = None, n

    def next(self) -> torch.Tensor:
        if self.pos + self.bs > self.n:
            self.perm = torch.randperm(self.n, device=self.device, generator=self.g)
            self.pos = 0
        idx = self.perm[self.pos:self.pos + self.bs]
        self.pos += self.bs
        return idx


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None, help="run name (default: the config's kind). Outputs go to runs/<name>/")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.lr=1e-4 model.depth=12")
    ap.add_argument("--resume", default="auto", help="'auto' (resume from runs/<name>/ckpt/latest.pt if present) | 'none' | path to another run's "
                         "checkpoint to branch from (own WandB run and best.pt; later restarts use runs/<name>/ckpt/latest.pt)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    kind = cfg["kind"]
    tc, ec, lc = cfg["train"], cfg["eval"], cfg["log"]
    name = args.name or kind
    run_dir = Path(lc["root"]) / name
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    (run_dir / "samples").mkdir(exist_ok=True)
    for k in ("sample_every", "fid_every", "ckpt_every", "snapshot_every"):
        assert ec.get(k, 0) % lc["log_every"] == 0, f"eval.{k} must be a multiple of log.log_every"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(tc["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    amp = tc.get("amp", "bf16") == "bf16" and device.type == "cuda"

    # ------------------------------------------------------------------ data (training-split latents only)
    cache = torch.load(cfg["data"]["latents"], map_location="cpu")
    h = cache["h"]
    if cfg["data"].get("flip", True) and cache.get("h_flip") is not None:
        h = torch.cat([h, cache["h_flip"]])
    if cfg["data"].get("limit"):
        h = h[: cfg["data"]["limit"]]
    normalizer = LatentNormalizer.load(cfg["data"]["stats"])
    x_all = normalizer.normalize(h.float()).to(device)
    del cache, h
    print(f"[data] latent {tuple(x_all.shape)} on {device}  (mean {x_all.mean():+.3f}, std {x_all.std():.3f})")

    # ------------------------------------------------------------------ model / method / optimizer
    model = build_model(cfg["model"]).to(device)
    n_params = check_param_cap(model, kind)
    method = build_method(kind, cfg["method"])
    assert method.nfe <= NFE_CAPS[kind], f"NFE {method.nfe} > budget {NFE_CAPS[kind]}"
    print(f"[method] {method.describe()}")
    ema = EMA(model, tc["ema_decay"], warmup=tc.get("ema_warmup", True))
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], betas=tuple(tc.get("betas", (0.9, 0.999))),
                            weight_decay=tc.get("weight_decay", 0.0), fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(tc))

    step, train_time, best_fid, wandb_id = 0, 0.0, float("inf"), None
    latest = run_dir / "ckpt" / "latest.pt"
    resume_path = None if args.resume == "none" else (latest if args.resume == "auto" else Path(args.resume))
    if args.resume not in ("none", "auto") and latest.exists():
        resume_path = latest   # a branched run that was interrupted continues from its own latest.pt
    if resume_path is not None and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, train_time = ck["step"], ck.get("train_time", 0.0)
        best_fid, wandb_id = ck.get("best_fid", float("inf")), ck.get("wandb_id")
        if resume_path.resolve() != latest.resolve():   # branched from another run: own WandB run and own best.pt
            best_fid, wandb_id = float("inf"), None
            cfg.setdefault("log", {})["branched_from"] = str(resume_path)
        print(f"[resume] resuming from {resume_path} at step {step}")
    dump_config(cfg, run_dir / "config.yaml")

    train_model = torch.compile(model) if tc.get("compile", False) and device.type == "cuda" else model

    # ------------------------------------------------------------------ logging
    wb = None
    if lc.get("wandb_mode", "online") != "disabled":
        import wandb
        wandb_id = wandb_id or uuid.uuid4().hex[:8]          # keeps logging to the same WandB run after a restart
        wb = wandb.init(project=lc["wandb_project"], name=name, id=wandb_id, resume="allow", dir=str(run_dir),
                        mode=lc["wandb_mode"], config={**cfg, "n_params": n_params, "method_desc": method.describe(),
                                                       "num_train_latents": len(x_all)})
        wb.summary["n_params"] = n_params
    metrics_f = open(run_dir / "metrics.jsonl", "a")

    def log(d: dict):
        d = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in d.items()}
        if wb is not None:
            wb.log(d, step=step)
        metrics_f.write(json.dumps({"step": step, **{k: v for k, v in d.items() if isinstance(v, float)}}) + "\n")
        metrics_f.flush()

    # ------------------------------------------------------------------ evaluation (AE / Inception loaded on first use)
    res = {}

    def ae():
        if "ae" not in res:
            res["ae"] = FluxAE(cfg["ae"], device=device)
        return res["ae"]

    def fid_eval():
        if "fid" not in res:
            res["fid"] = FIDEvaluator(ec["ref_stats"], device=str(device))
        return res["fid"]

    grid_noise = make_noise(method.noise_shape(model) or tuple(x_all.shape[1:]), ec.get("n_grid", 64),
                            seed=ec.get("grid_seed", 0))

    def eval_samples():
        x, _ = generate_latents(method, ema.model, len(grid_noise), seed=0, noise=grid_noise, device=device, amp=amp)
        imgs = decode_to_uint8(ae(), normalizer, x, batch_size=ec.get("decode_batch", 100))
        path = run_dir / "samples" / f"step_{step:07d}.png"
        save_grid(imgs, path, nrow=8)
        d = {"samples/latent_std": x.std().item()}
        if wb is not None:
            import wandb
            d["samples/grid"] = wandb.Image(str(path), caption=f"step {step} (EMA, {method.describe()['sampler']})")
        log(d)

    def eval_fid() -> float:
        t0 = time.time()
        x, nfe = generate_latents(method, ema.model, ec["fid_num"], seed=ec.get("fid_seed", 1234),
                                  batch_size=ec.get("fid_batch", 1000), device=device, amp=amp)
        imgs = decode_to_uint8(ae(), normalizer, x, batch_size=ec.get("decode_batch", 100))
        scores = fid_eval()(imgs)
        del x, imgs
        torch.cuda.empty_cache()                                    # hand eval memory back to runs sharing the GPU
        d = {f"fid/{k}": v for k, v in scores.items()}
        d.update({"fid/nfe": nfe, "fid/eval_minutes": (time.time() - t0) / 60})
        log(d)
        print(f"[fid] step {step}: " + ", ".join(f"{k}={v:.3f}" for k, v in scores.items()) + f" (NFE {nfe})")
        return scores[Path(ec["ref_stats"][0]).stem]                # best is chosen by the first reference stats

    def ckpt_obj(full: bool, **extra):
        obj = {"kind": kind, "step": step, "cfg": cfg, "n_params": n_params, "method": method.describe(),
               "ema": ema.state_dict(), **extra}
        if full:
            obj.update(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                       train_time=train_time, best_fid=best_fid, wandb_id=wandb_id)
        return obj

    # ------------------------------------------------------------------ training loop
    sampler = GPUBatchSampler(len(x_all), tc["batch_size"], device, seed=tc["seed"] + step)
    model.train()
    acc, n_acc = {}, 0
    skipped = 0
    t_last = time.time()
    print(f"[train] {name}: step {step} -> {tc['max_steps']}, batch {tc['batch_size']}, amp={amp}, "
          f"compile={tc.get('compile', False)}")
    stop = {"sig": None}                             # SIGTERM/SIGINT/SIGUSR1: save latest.pt at the next step, then exit

    def request_stop(signum, _frame):
        stop["sig"] = signum
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, request_stop)

    while step < tc["max_steps"]:
        if stop["sig"] is not None:
            train_time += time.time() - t_last
            atomic_save(ckpt_obj(True), latest)
            print(f"[stop] {name}: signal {signal.Signals(stop['sig']).name} at step {step}; saved {latest}. "
                  f"Rerun the same command to resume.", flush=True)
            if wb is not None:
                wb.finish(exit_code=1)
            metrics_f.close()
            sys.exit(128 + stop["sig"])
        x0 = x_all[sampler.next()]
        with autocast(amp):
            loss, logs = method.loss(train_model, x0, step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip = tc.get("grad_clip", 1.0) or float("inf")         # 0 = no clipping, only log the norm
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        if tc.get("skip_nonfinite") and not torch.isfinite(gn):   # optional: drop a NaN/inf update (one sync per step)
            skipped += 1
            opt.zero_grad(set_to_none=True)
            gn = torch.zeros_like(gn)
        else:
            opt.step()
        sched.step()
        ema.update(model, step)
        step += 1

        for k, v in {"loss": loss.detach(), "grad_norm": gn, **logs}.items():
            acc[k] = acc.get(k, 0.0) + v.float()
        n_acc += 1

        if step % lc["log_every"] == 0:
            vals = {k: (v / n_acc).item() for k, v in acc.items()}
            if not math.isfinite(vals["loss"]):
                raise FloatingPointError(f"step {step}: loss is {vals['loss']}. Lower the lr or check grad_clip.")
            dt = time.time() - t_last
            train_time += dt
            d = {f"train/{k}": v for k, v in vals.items()}
            d.update({"train/lr": sched.get_last_lr()[0], "train/epoch": step * tc["batch_size"] / len(x_all),
                      "train/ema_decay": ema.current_decay(step), "perf/it_per_s": n_acc / dt,
                      "perf/train_hours": train_time / 3600})
            if tc.get("skip_nonfinite"):
                d["train/skipped_updates"] = skipped
            if device.type == "cuda":
                d["perf/gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            log(d)
            print(f"step {step:7d} | loss {vals['loss']:.4f} | gn {vals['grad_norm']:.3f} | "
                  f"lr {d['train/lr']:.2e} | {d['perf/it_per_s']:.1f} it/s | {train_time / 3600:.2f} h", flush=True)
            acc, n_acc = {}, 0

            done = step >= tc["max_steps"]
            if ec.get("sample_every") and (step % ec["sample_every"] == 0 or done):
                eval_samples()
            if ec.get("fid_every") and (step % ec["fid_every"] == 0 or done):
                f = eval_fid()
                if f < best_fid:
                    best_fid = f
                    atomic_save(ckpt_obj(False, fid=f), run_dir / "ckpt" / "best.pt")
                    print(f"[ckpt] new best: {f:.3f} @ step {step}")
                    if wb is not None:
                        wb.summary["best_fid"], wb.summary["best_step"] = f, step
            if ec.get("snapshot_every") and step % ec["snapshot_every"] == 0:
                atomic_save(ckpt_obj(False), run_dir / "ckpt" / f"ema_{step:07d}.pt")
            if step % ec["ckpt_every"] == 0 or done:
                atomic_save(ckpt_obj(True), latest)
            model.train()
            t_last = time.time()                     # evaluation/saving time is excluded from training time

    print(f"[done] {name}: {step} steps, training time {train_time / 3600:.2f} h, best FID {best_fid:.3f}")
    if wb is not None:
        wb.summary["train_hours"] = train_time / 3600
        wb.finish()
    metrics_f.close()


if __name__ == "__main__":
    main()
