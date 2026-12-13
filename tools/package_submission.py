"""Build the submission zips, checking every count and image format first.

    uv run python tools/package_submission.py --id 2020123456 --report report/report.pdf \
        --vae runs/tdvae_wide16_b0.2/ckpt/best.pt --diffusion runs/diffusion_c288/ckpt/best.pt --flow runs/flow/ckpt/best.pt

    -> submit/<ID>-project2-submit.zip   (iCampus) = code zip + report PDF + samples zip
         <ID>-project2-code.zip          tracked files of the git HEAD (git archive), no data / runs / outputs
         <ID>-project2-report.pdf
         <ID>-project2-samples.zip       vae/ diffusion/ flow/, 20 PNGs each   (outputs/<model>/qual)
       submit/<ID>-project2-code.zip, submit/<ID>-project2-samples.zip   (also written separately; with --skip_report
                                         only these, and the submit zip is assembled by hand with the PDF)
       submit/<ID>-project2-fid.zip      (Google Drive) vae/ diffusion/ flow/, 10,000 PNGs each   (outputs/<model>/fid)
       submit/<ID>-project2-ckpt.zip     (Google Drive) vae/ diffusion/ flow/: the final checkpoint (EMA weights + config)
                                         + sample_meta.json (sampler, NFE, seeds used for the submitted images)
                                         + latent_stats.pt (latent normalization, so sample.py needs no dataset)

Each outputs/<model>/sample_meta.json must name the checkpoint given here, so the zipped images and checkpoints
belong together. PNGs are stored without recompression (they are already compressed).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401

from common.imageio import check_png_folder

MODELS = ("vae", "diffusion", "flow")


def same_path(a: str | Path, b: str | Path) -> bool:
    return Path(a).resolve() == Path(b).resolve()


def zip_folders(zip_path: Path, folders: dict[str, list[Path]]):
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as z:
        for name, files in folders.items():
            for f in files:
                z.write(f, f"{name}/{f.name}")
    print(f"[zip] {zip_path}  ({sum(len(v) for v in folders.values())} files, {zip_path.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="student ID used in the file names")
    ap.add_argument("--report", default=None, help="report PDF (required unless --skip_report)")
    ap.add_argument("--skip_report", action="store_true", help="build the code, samples, fid and ckpt zips but not the iCampus zip (add the PDF yourself)")
    for m in MODELS:
        ap.add_argument(f"--{m}", required=True, help=f"final {m} checkpoint (the one sample.py used)")
    ap.add_argument("--latent_stats", default="cache/latents/latent_stats.pt",
                    help="latent normalization statistics, copied next to each checkpoint in the ckpt zip")
    ap.add_argument("--outputs_root", default="outputs")
    ap.add_argument("--out", default="submit")
    ap.add_argument("--allow_dirty", action="store_true", help="package the code even with uncommitted changes")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    root = Path(args.outputs_root)
    pre = f"{args.id}-project2"

    # ------------------------------------------------------------------ checks
    if not Path(args.latent_stats).exists():
        raise SystemExit(f"{args.latent_stats} not found (tools/prepare_latents.py writes it)")
    qual, fid, metas = {}, {}, {}
    for m in MODELS:
        d = root / m
        meta_path = d / "sample_meta.json"
        if not meta_path.exists():
            raise SystemExit(f"{meta_path} is missing: run sample.py --out {d} first")
        meta = json.loads(meta_path.read_text())
        ckpt = getattr(args, m)
        if not Path(ckpt).exists():
            raise SystemExit(f"{m}: checkpoint {ckpt} not found")
        if not same_path(meta["ckpt"], ckpt):
            raise SystemExit(f"{m}: {meta_path} was made from {meta['ckpt']}, not {ckpt}. Rerun sample.py or fix --{m}.")
        qual[m] = check_png_folder(d / "qual", expected=20)
        fid[m] = check_png_folder(d / "fid", expected=10_000)
        metas[m] = meta_path
        print(f"[ok] {m}: 20 qualitative + 10,000 FID PNGs (128x128 RGB), from {ckpt} (step {meta.get('ckpt_step')})")

    if not args.skip_report:
        if not args.report or not Path(args.report).exists():
            raise SystemExit("--report PDF not found (or pass --skip_report to build the other zips now)")
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty and not args.allow_dirty:
        raise SystemExit(f"uncommitted changes in tracked files (the code zip is the git HEAD):\n{dirty}\n"
                         "commit them, or pass --allow_dirty")

    # ------------------------------------------------------------------ Google Drive zips
    zip_folders(out / f"{pre}-fid.zip", fid)
    ckpt_zip = out / f"{pre}-ckpt.zip"
    with zipfile.ZipFile(ckpt_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for m in MODELS:
            z.write(getattr(args, m), f"{m}/{Path(getattr(args, m)).name}")
            z.write(metas[m], f"{m}/sample_meta.json")
            z.write(args.latent_stats, f"{m}/latent_stats.pt")   # normalization stats, so sample.py runs without the data
    print(f"[zip] {ckpt_zip}  ({ckpt_zip.stat().st_size / 1e6:.1f} MB)")

    # ------------------------------------------------------------------ iCampus zip
    code_zip = out / f"{pre}-code.zip"
    code_zip.unlink(missing_ok=True)
    subprocess.run(["git", "archive", "--format=zip", f"--prefix={pre}-code/", "-o", str(code_zip), "HEAD"], check=True)
    print(f"[zip] {code_zip}  ({code_zip.stat().st_size / 1e6:.1f} MB)")
    samples_zip = out / f"{pre}-samples.zip"
    zip_folders(samples_zip, qual)
    if args.skip_report:
        print(f"[skip] no report: put {code_zip.name}, {pre}-report.pdf and {samples_zip.name} into {pre}-submit.zip yourself")
        return
    submit_zip = out / f"{pre}-submit.zip"
    with zipfile.ZipFile(submit_zip, "w", compression=zipfile.ZIP_STORED) as z:
        z.write(code_zip, code_zip.name)
        z.write(args.report, f"{pre}-report.pdf")
        z.write(samples_zip, samples_zip.name)
    print(f"[zip] {submit_zip}  ({submit_zip.stat().st_size / 1e6:.1f} MB): {code_zip.name}, "
          f"{pre}-report.pdf, {samples_zip.name}")

if __name__ == "__main__":
    main()
