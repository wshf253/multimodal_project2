"""Report figures from the runs' metrics.jsonl files (the same numbers WandB shows) and from sampler sweeps.

    uv run python tools/plot_curves.py --runs runs/vae_b* runs/diffusion runs/flow --out report/figs
    uv run python tools/plot_curves.py --sweep outputs/diffusion/sampler_sweep.json outputs/flow/sampler_sweep.json \
        --out report/figs
        -> report/figs/loss_<kind>.{pdf,png}     training loss vs step (one panel per model kind)
           report/figs/fid_<reference>.{pdf,png} FID during training (EMA weights, 10k samples) vs step
           report/figs/vae_terms.{pdf,png}       VAE reconstruction / KL / active latent units vs step
           report/figs/sampler_sweep.{pdf,png}   FID vs NFE for each sampler (one panel per model)

PDFs are vector, for LaTeX; PNGs are for previews and slides. Each run keeps its color in every figure
(runs are colored in the order given), and every line is named at its right end as well as in the legend.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import yaml  # noqa: E402

# Validated categorical palette (light mode), assigned in this fixed order and never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.5, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def read_run(run: Path) -> dict:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    return {"name": run.name, "kind": cfg["kind"], "cfg": cfg, "rows": rows}


def series(rows, key):
    pts = [(r["step"], r[key]) for r in rows if key in r and r[key] is not None]
    pts = sorted(dict(pts).items())                      # a resumed run may log a step twice: keep the last value
    return [p[0] for p in pts], [p[1] for p in pts]


def ema_smooth(y, n=20):
    a, out, m = 2 / (n + 1), [], None
    for v in y:
        m = v if m is None else a * v + (1 - a) * m
        out.append(m)
    return out


def label(run) -> str:
    if run["kind"] == "vae":
        return f"{run['name']} (β={run['cfg']['method'].get('beta', 1)})"
    return run["name"]


def end_labels(ax, items, min_gap=0.07):
    """Name each line at its right end; labels are spread vertically so close line ends don't collide.
    items: [(xs, ys, text)]. Call after all lines of the axes are drawn."""
    ax.get_xlim(), ax.get_ylim()                                      # settle autoscaled limits before using them
    to_frac = ax.transScale + ax.transLimits                          # data -> axes fraction (scale aware)
    pts = [(to_frac.transform((xs[-1], ys[-1])), xs[-1], ys[-1], t) for xs, ys, t in items if xs]
    pts.sort(key=lambda p: p[0][1])
    placed = []
    for (fx, fy), x, y, t in pts:
        fy = min(max(fy, 0.0), 1.0)
        fy = max(fy, placed[-1] + min_gap) if placed else fy
        placed.append(fy)
    if placed and placed[-1] > 1.0:                                   # shift the stack back down into the axes
        shift = placed[-1] - 1.0
        placed = [f - shift for f in placed]
    for ((fx, _), x, y, t), fy in zip(pts, placed):
        ax.annotate(t, (x, y), xytext=(fx + 0.02, fy), textcoords="axes fraction", va="center", fontsize=7,
                    color=TEXT, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.5, shrinkA=0, shrinkB=2))


def plain_log(ax, axis="y", ticks=None):
    """Log axis with plain-number tick labels (5, 10, 20) instead of 2x10^1 notation."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    if ticks is not None:
        (ax.set_yticks if axis == "y" else ax.set_xticks)(ticks)
    else:
        lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
        decades = math.log10(hi / lo) if lo > 0 else 2
        subs = (1, 2, 5) if decades > 1.2 else (1, 2, 3, 5) if decades > 0.5 else tuple(range(1, 10))
        a.set_major_locator(LogLocator(base=10, subs=subs))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"saved: {out / name}.pdf / .png")


def panel_grid(n):
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 2.6), squeeze=False)
    return fig, axes[0]


def plot_runs(runs, out: Path, smooth: int):
    color = {r["name"]: SERIES[i % len(SERIES)] for i, r in enumerate(runs)}
    if len(runs) > len(SERIES):
        print(f"warning: {len(runs)} runs > {len(SERIES)} colors; plot fewer runs per call")
    kinds = list(dict.fromkeys(r["kind"] for r in runs))

    # training loss, one panel per kind (their losses have different scales)
    for kind in kinds:
        fig, (ax,) = panel_grid(1)
        group = [r for r in runs if r["kind"] == kind]
        ends = []
        for r in group:
            xs, ys = series(r["rows"], "train/loss")
            ys = ema_smooth(ys, smooth)
            ax.plot(xs, ys, color=color[r["name"]], label=label(r))
            ends.append((xs, ys, r["name"]))
        ax.set(xlabel="training step", ylabel="loss (EMA-smoothed)",
               title={"vae": "VAE: negative ELBO (β-weighted, summed over dims)",
                      "diffusion": "Diffusion: weighted MSE", "flow": "Flow matching: velocity MSE"}[kind])
        if kind == "vae":
            ax.set_yscale("log")
            plain_log(ax)
        if len(group) > 1:
            ax.legend()
            end_labels(ax, ends)
        save(fig, out, f"loss_{kind}")

    # FID during training, one figure per reference statistics file
    refs = list(dict.fromkeys(k for r in runs for row in r["rows"] for k in row
                              if k.startswith("fid/") and k not in ("fid/nfe", "fid/eval_minutes")))
    for ref in refs:
        fig, axes = panel_grid(len(kinds))
        for ax, kind in zip(axes, kinds):
            group = [r for r in runs if r["kind"] == kind]
            ends = []
            for r in group:
                xs, ys = series(r["rows"], ref)
                if xs:
                    ax.plot(xs, ys, color=color[r["name"]], marker="o", markersize=4, label=label(r))
                    ends.append((xs, ys, f"{ys[-1]:.2f}"))
            n = group[0]["cfg"]["eval"].get("fid_num", 10_000)
            ax.set(xlabel="training step", ylabel=f"FID ({n:,} samples, EMA)", title=kind, yscale="log")
            plain_log(ax)
            if len(group) > 1:
                ax.legend()
            end_labels(ax, ends)
        fig.suptitle(f"FID vs {ref.removeprefix('fid/')}", fontsize=9)
        fig.tight_layout()
        save(fig, out, ref.replace("/", "_"))

    # VAE terms
    vaes = [r for r in runs if r["kind"] == "vae"]
    if vaes:
        keys = [("train/recon_sum", "reconstruction (sum of sq. err.)", "log"), ("train/kl", "KL (nats)", "log"),
                ("train/active_units", "active latent units", "linear")]
        fig, axes = panel_grid(3)
        for ax, (key, name, scale) in zip(axes, keys):
            ends = []
            for r in vaes:
                xs, ys = series(r["rows"], key)
                ys = ema_smooth(ys, smooth)
                ax.plot(xs, ys, color=color[r["name"]], label=label(r))
                ends.append((xs, ys, f"β={r['cfg']['method'].get('beta', 1)}"))
            ax.set(xlabel="training step", title=name, yscale=scale)
            if scale == "log":
                plain_log(ax)
            end_labels(ax, ends)
        axes[0].legend()
        fig.tight_layout()
        save(fig, out, "vae_terms")


def plot_sweeps(paths, out: Path):
    fig, axes = panel_grid(len(paths))
    for ax, p in zip(axes, paths):
        d = json.loads(Path(p).read_text())
        rows = d["rows"]
        ref = next(iter(rows[0]["fid"]))                       # first reference = the one used for selection
        samplers = list(dict.fromkeys(r["sampler"] for r in rows))
        ends = []
        for i, s in enumerate(samplers):
            pts = sorted((r["nfe"], r["fid"][ref]) for r in rows if r["sampler"] == s)
            xs, ys = [a for a, _ in pts], [b for _, b in pts]
            ax.plot(xs, ys, color=SERIES[i], marker="o", markersize=4, label=s)
            ends.append((xs, ys, s))
        ax.set(xlabel="NFE (network evaluations per image)", ylabel=f"FID vs {ref}", xscale="log", yscale="log",
               title=f"{d['kind']} (step {rows[0]['ckpt_step']:,})")
        plain_log(ax, "x", ticks=sorted({r["nfe"] for r in rows}))
        plain_log(ax)
        ax.axvline(50, color=TEXT2, linewidth=0.8, linestyle=":")
        ax.annotate("NFE budget", (50, 1), xycoords=("data", "axes fraction"), xytext=(-3, -3),
                    textcoords="offset points", ha="right", va="top", fontsize=7, color=TEXT2)
        ax.legend()
        end_labels(ax, ends)
    fig.tight_layout()
    save(fig, out, "sampler_sweep")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="run folders (runs/<name>)")
    ap.add_argument("--sweep", nargs="*", default=[], help="sampler_sweep.json files")
    ap.add_argument("--out", default="report/figs")
    ap.add_argument("--smooth", type=int, default=20, help="EMA span (in logged points) for loss curves")
    args = ap.parse_args()
    if args.runs:
        plot_runs([read_run(Path(r)) for r in args.runs], Path(args.out), args.smooth)
    if args.sweep:
        plot_sweeps(args.sweep, Path(args.out))
    if not args.runs and not args.sweep:
        ap.error("give --runs and/or --sweep")


if __name__ == "__main__":
    main()
