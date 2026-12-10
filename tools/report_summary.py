"""Settings-and-results table for the report, collected from runs and sampling outputs.

    uv run python tools/report_summary.py --runs runs/vae_b1 runs/diffusion runs/flow --out report
        -> report/summary.md    one column per run (markdown, to read or paste)
           report/summary.tex   the same table for LaTeX (booktabs)
           report/summary.json  every collected value

Sources: runs/<name>/config.yaml and metrics.jsonl (training settings, time, memory, best FID during training),
runs/<name>/ckpt/best.pt (parameter count, step, sampler), and outputs/*/sample_meta.json whose checkpoint
belongs to the run (sampling seed, NFE) with outputs/*/clean_fid_test_fid.json (final clean-fid FID).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
import yaml


def last(rows, key):
    vals = [r[key] for r in rows if key in r]
    return vals[-1] if vals else None


def collect(run: Path, outputs_root: Path) -> dict:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    tc, ec, mc = cfg["train"], cfg["eval"], cfg["model"]
    best = torch.load(run / "ckpt" / "best.pt", map_location="cpu", weights_only=False)
    m = best["method"]
    first_ref = "fid/" + Path(ec["ref_stats"][0]).stem
    fids = [(r["step"], r[first_ref]) for r in rows if first_ref in r]
    its = sorted(r["perf/it_per_s"] for r in rows if "perf/it_per_s" in r)
    mem = [r["perf/gpu_mem_gb"] for r in rows if "perf/gpu_mem_gb" in r]
    d = {
        "run": run.name, "kind": best["kind"],
        "network": {k: v for k, v in mc.items()},
        "params_M": best["n_params"] / 1e6,
        "objective": {k: v for k, v in m.items() if k not in ("sampler", "steps", "nfe", "eta", "timestep_spacing", "t_range")},
        "optimizer": f"AdamW (β={tuple(tc['betas'])}, wd={tc['weight_decay']})",
        "lr": f"{tc['lr']:g}, {tc['lr_warmup']} warmup, {tc['lr_schedule']}",
        "batch_size": tc["batch_size"], "max_steps": tc["max_steps"],
        "steps_trained": max((r["step"] for r in rows), default=0),
        "epochs": last(rows, "train/epoch"),
        "grad_clip": tc.get("grad_clip"), "precision": tc.get("amp"),
        "ema_decay": tc["ema_decay"],
        "train_hours": last(rows, "perf/train_hours"),
        "median_it_per_s": its[len(its) // 2] if its else None,
        "peak_gpu_mem_gb": max(mem) if mem else None,
        "selection": f"lowest FID vs {Path(ec['ref_stats'][0]).stem} every {ec["fid_every"]:,} steps (EMA, {ec["fid_num"]:,} samples)",
        "best_step": best["step"],
        "best_fid_train_ref": min((f for _, f in fids), default=None),
        "sampler": m.get("sampler"), "sampler_steps": m.get("steps"), "nfe": m.get("nfe"),
    }
    for meta_path in sorted(outputs_root.glob("*/sample_meta.json")):
        meta = json.loads(meta_path.read_text())
        if Path(meta["ckpt"]).resolve().parent.parent != run.resolve():
            continue
        out = meta_path.parent
        s = meta["sets"].get("fid", {})
        entry = {"folder": str(out), "ckpt_step": meta["ckpt_step"], "sampler": meta["method"].get("sampler"),
                 "steps": meta["method"].get("steps"), "nfe": s.get("nfe_per_image"), "seed": s.get("seed"),
                 "qual_seed": meta["sets"].get("qual", {}).get("seed"), "sampling_seconds": s.get("seconds")}
        cf = out / "clean_fid_test_fid.json"
        if cf.is_file():
            entry["clean_fid_test"] = json.loads(cf.read_text())["fid"]
        d.setdefault("outputs", []).append(entry)
    return d


ROWS = [  # (label, function of the collected dict)
    ("Network", lambda d: ", ".join(f"{k}={v}" for k, v in d["network"].items())),
    ("Parameters", lambda d: f"{d['params_M']:.2f}M"),
    ("Objective", lambda d: ", ".join(f"{k}={v}" for k, v in d["objective"].items())),
    ("Optimizer", lambda d: d["optimizer"]),
    ("Learning rate", lambda d: d["lr"]),
    ("Batch size", lambda d: d["batch_size"]),
    ("Updates", lambda d: f"{d['steps_trained']:,} / {d['max_steps']:,} ({d['epochs'] or 0:.0f} epochs)"),
    ("Grad clip / precision", lambda d: f"{d['grad_clip'] or 'none'} / {d['precision']}"),
    ("EMA decay", lambda d: d["ema_decay"]),
    ("Training time", lambda d: f"{d['train_hours']:.1f} h" if d["train_hours"] else "-"),
    ("Throughput", lambda d: f"{d['median_it_per_s']:.1f} it/s" if d["median_it_per_s"] else "-"),
    ("Peak GPU memory", lambda d: f"{d['peak_gpu_mem_gb']:.1f} GB" if d["peak_gpu_mem_gb"] else "-"),
    ("Checkpoint selection", lambda d: d["selection"]),
    ("Selected step", lambda d: f"{d['best_step']:,}"),
    ("FID vs train stats (in training)", lambda d: f"{d['best_fid_train_ref']:.2f}" if d["best_fid_train_ref"] else "-"),
    ("Sampler", lambda d: "; ".join(f"{o['sampler']}" + (f", {o['steps']} steps" if o["steps"] else "")
                                    for o in d.get("outputs", [])) or d["sampler"]),
    ("NFE", lambda d: "; ".join(str(o["nfe"]) for o in d.get("outputs", [])) or d["nfe"]),
    ("Seeds (FID / qualitative)", lambda d: "; ".join(f"{o['seed']} / {o['qual_seed']}" for o in d.get("outputs", [])) or "-"),
    ("Final FID (clean-fid, test 10k)", lambda d: "; ".join(f"{o['clean_fid_test']:.2f}" for o in d.get("outputs", [])
                                                            if "clean_fid_test" in o) or "-"),
]


def tex_escape(s: str) -> str:
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("β", r"$\beta$"), ("ε", r"$\epsilon$")]:
        s = s.replace(a, b)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--outputs_root", default="outputs")
    ap.add_argument("--out", default="report")
    args = ap.parse_args()

    data = [collect(Path(r), Path(args.outputs_root)) for r in args.runs]
    table = [[label] + [str(f(d)) for d in data] for label, f in ROWS]
    head = ["Setting"] + [f"{d['run']} ({d['kind']})" for d in data]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in table]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    cols = "l" + "p{4.2cm}" * len(data)
    tex = [r"\begin{tabular}{" + cols + "}", r"\toprule", " & ".join(map(tex_escape, head)) + r" \\", r"\midrule"]
    tex += [" & ".join(map(tex_escape, r)) + r" \\" for r in table] + [r"\bottomrule", r"\end{tabular}"]
    (out / "summary.tex").write_text("\n".join(tex) + "\n")
    (out / "summary.json").write_text(json.dumps(data, indent=1, default=str))
    print("\n".join(md))
    print(f"\nsaved: {out / 'summary.md'}, {out / 'summary.tex'}, {out / 'summary.json'}")


if __name__ == "__main__":
    main()
