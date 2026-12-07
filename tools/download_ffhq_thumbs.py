"""Download FFHQ thumbnails128x128 (70,000 PNGs) from the official Google Drive files listed in ffhq-dataset-v2.json.

Replaces the download loop of NVIDIA's download_ffhq.py (--thumbs), which fails on today's Google Drive:
* requests Drive's current direct-download endpoint (drive.usercontent.google.com, confirm=t)
* verifies every file against the size and MD5 in the official JSON; verified files are skipped on rerun
* accepts files you already have from another copy if they match the official file MD5 or pixel MD5,
  moving them into the official layout (thumbnails128x128/NN000/NNNNN.png) when they sit elsewhere
* retries each file with growing waits, and pauses all workers when Drive signals rate limiting
* when Drive answers with something other than the PNG, saves that response under <ffhq_dir>/drive_errors/
  and prints its page title, so the cause can be read

Exit codes: 0 = all files verified, 1 = some files failed, 2 = stopped because Drive keeps refusing (rerun later).

    uv run python tools/download_ffhq_thumbs.py --ffhq_dir data/ffhq
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.ffhq_check import check_file  # noqa: E402

URL_TEMPLATE = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
REFUSALS = ("rate_limited", "access_denied")          # Drive-wide refusals: pause everyone, not just one file


class DriveError(Exception):
    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail = kind, detail


def drive_file_id(url: str) -> str:
    q = parse_qs(urlparse(url).query)
    if "id" in q:
        return q["id"][0]
    m = re.search(r"/d/([^/]+)", url)
    if not m:
        raise ValueError(f"cannot find a Google Drive file id in {url}")
    return m.group(1)


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def classify(resp: requests.Response, data: bytes) -> DriveError:
    """Explain a response that is not the expected PNG."""
    text = data[:50_000].decode("utf-8", "replace")
    low = text.lower()
    m = re.search(r"<title>(.*?)</title>", text, re.S | re.I)
    title = html.unescape(m.group(1)).strip() if m else ""
    detail = f"HTTP {resp.status_code}, {len(data)} bytes, {resp.headers.get('content-type', '?')}"
    if title:
        detail += f', page title "{title}"'
    if resp.status_code == 429 or any(s in low for s in ("quota exceeded", "too many users", "too many requests",
                                                          "rate limit", "unusual traffic")):
        return DriveError("rate_limited", detail)
    if resp.status_code in (401, 403) or "accounts.google.com" in resp.url or "sign in" in low:
        return DriveError("access_denied", detail)
    if "virus" in low:
        return DriveError("virus_scan_page", detail)
    if resp.status_code >= 500:
        return DriveError("server_error", detail)
    if "html" in resp.headers.get("content-type", "") or low.lstrip().startswith(("<!doctype", "<html")):
        return DriveError("unexpected_page", detail)
    return DriveError("wrong_content", detail + " (size or MD5 does not match the JSON)")


class Downloader:
    def __init__(self, ffhq_dir: Path, url_template: str, max_retries: int, max_refusals: int,
                 min_pause: float, max_pause: float, give_up_after: float):
        self.dir, self.url_template = ffhq_dir, url_template
        self.max_retries, self.max_refusals = max_retries, max_refusals
        self.min_pause, self.max_pause, self.give_up_after = min_pause, max_pause, give_up_after
        self.local = threading.local()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.pause_until = 0.0              # shared pause when Drive refuses
        self.pause = 0.0                    # current pause length (doubles while refusals continue)
        self.refused_since = None           # time of the first refusal since the last success
        self.saved_kinds: dict[str, int] = {}
        self.stop_reason = ""
        (self.dir / "drive_errors").mkdir(exist_ok=True)

    def session(self) -> requests.Session:
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
            self.local.s.headers["User-Agent"] = USER_AGENT
        return self.local.s

    def save_evidence(self, err: DriveError, spec: dict, resp: requests.Response, data: bytes):
        with self.lock:
            n = self.saved_kinds.get(err.kind, 0)
            self.saved_kinds[err.kind] = n + 1
        if n >= 3:                           # keep a few examples per kind
            return
        stem = self.dir / "drive_errors" / f"{err.kind}_{n}"
        stem.with_suffix(".body").write_bytes(data[:2_000_000])
        stem.with_suffix(".txt").write_text(
            f"file: {spec['file_path']}\nrequested: {resp.request.url}\nfinal url: {resp.url}\n"
            f"status: {resp.status_code}\n{err.detail}\n\nheaders:\n"
            + "\n".join(f"  {k}: {v}" for k, v in resp.headers.items()))
        if n == 0:
            print(f"\n[drive] {err.kind} on {spec['file_path']}: {err.detail}\n"
                  f"        saved the response to {stem}.body / .txt", flush=True)

    def wait_if_paused(self):
        while not self.stop.is_set():
            left = self.pause_until - time.time()
            if left <= 0:
                return
            time.sleep(min(left, 1.0))

    def on_refusal(self):
        with self.lock:
            now = time.time()
            if self.refused_since is None:
                self.refused_since = now
            if now >= self.pause_until:      # start (or extend) one shared pause
                self.pause = min(self.max_pause, max(self.min_pause, self.pause * 2))
                self.pause_until = now + self.pause
                print(f"\n[drive] Google Drive is refusing requests; pausing all workers for {self.pause:.0f}s", flush=True)
            if now - self.refused_since > self.give_up_after:
                self.stop_reason = (f"Google Drive has refused requests for over {self.give_up_after / 60:.0f} minutes")
                self.stop.set()

    def on_success(self):
        if self.refused_since is not None:
            with self.lock:
                self.refused_since, self.pause = None, 0.0

    def fetch(self, spec: dict) -> str:
        """Download one file. Returns 'ok' or raises DriveError after the retries are used up."""
        path = self.dir / spec["file_path"]
        url = self.url_template.format(id=drive_file_id(spec["file_url"]))
        last = None
        attempt, refusals = 0, 0
        while attempt < self.max_retries and not self.stop.is_set():
            self.wait_if_paused()
            if self.stop.is_set():
                break
            try:
                resp = self.session().get(url, timeout=60)
                data = resp.content
            except requests.RequestException as e:
                last = DriveError("network_error", repr(e))
                attempt += 1
                time.sleep(min(60, 2 ** attempt))
                continue
            if resp.status_code == 200 and len(data) == spec["file_size"] and md5_bytes(data) == spec["file_md5"]:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
                self.on_success()
                return "ok"
            last = classify(resp, data)
            self.save_evidence(last, spec, resp, data)
            if last.kind in REFUSALS:
                refusals += 1                # Drive-wide refusal: wait out the shared pause and try again,
                if refusals >= self.max_refusals:   # but give up on a file Drive keeps refusing on its own
                    break
                self.on_refusal()
                continue
            attempt += 1
            time.sleep(min(60, 2 ** attempt))
        raise last or DriveError("stopped", self.stop_reason)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffhq_dir", default="data/ffhq")
    ap.add_argument("--json", default="ffhq-dataset-v2.json", help="metadata JSON, relative to --ffhq_dir")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_retries", type=int, default=6, help="attempts per file for non-refusal errors")
    ap.add_argument("--max_refusals", type=int, default=8, help="give up on a file after Drive refuses it this often")
    ap.add_argument("--min_pause", type=float, default=30, help="first shared pause when Drive refuses (s)")
    ap.add_argument("--max_pause", type=float, default=600, help="longest shared pause when Drive refuses (s)")
    ap.add_argument("--give_up_after", type=float, default=1800,
                    help="stop (exit 2) after Drive has refused continuously for this long (s)")
    ap.add_argument("--url_template", default=URL_TEMPLATE)
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N thumbnails")
    args = ap.parse_args()

    ffhq_dir = Path(args.ffhq_dir)
    with open(ffhq_dir / args.json, "rb") as f:
        meta = json.load(f)
    specs = [item["thumbnail"] for item in meta.values()]
    if args.limit:
        specs = specs[: args.limit]
    for s in specs:                          # clean up partial files from interrupted runs
        tmp = ffhq_dir / (s["file_path"] + ".tmp")
        if tmp.exists():
            tmp.unlink()

    # ---- check what is already on disk: the official location first, then any other PNG with the same file name
    t0 = time.time()
    found: dict[int, list[Path]] = {}
    for p in ffhq_dir.rglob("*.png"):
        if p.stem.isdigit() and not {"drive_errors", "_unused"} & set(p.relative_to(ffhq_dir).parts):
            found.setdefault(int(p.stem), []).append(p)

    def resolve(spec):
        target = ffhq_dir / spec["file_path"]
        cands = [target] + [p for p in found.get(int(Path(spec["file_path"]).stem), []) if p != target]
        for c in cands:
            r = check_file(c, spec)
            if r:
                return spec, c, r, cands
        return spec, None, None, cands

    print(f"checking {sum(len(v) for v in found.values()):,} existing PNGs against the official MD5s ...", flush=True)
    with ThreadPoolExecutor(8) as ex:
        resolved = list(ex.map(resolve, specs, chunksize=256))
    todo, moved, parked, counts = [], 0, 0, {"file": 0, "pixels": 0}
    for spec, good, r, cands in resolved:
        target = ffhq_dir / spec["file_path"]
        if good is None:                     # will be downloaded to target; park other (bad) copies
            todo.append(spec)
            good = target
        else:
            counts[r] += 1
        if good != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            good.replace(target)
            moved += 1
        for c in cands:                      # park other copies so every file number exists once
            if c != target and c != good and c.is_file():
                dest = ffhq_dir / "_unused" / c.relative_to(ffhq_dir)
                dest.parent.mkdir(parents=True, exist_ok=True)
                c.replace(dest)
                parked += 1
    print(f"{len(specs) - len(todo):,} / {len(specs):,} thumbnails verified ({counts['file']:,} byte-identical, "
          f"{counts['pixels']:,} same pixels but re-saved PNG; {moved:,} moved into the official layout; "
          f"{parked:,} extra copies moved to {ffhq_dir / '_unused'}; {time.time() - t0:.0f}s)", flush=True)
    if todo:
        print(f"downloading {len(todo):,} missing or mismatched thumbnails with {args.workers} workers "
              f"(e.g. {[s['file_path'] for s in todo[:3]]})", flush=True)
    if not todo:
        print("All thumbnails present and verified.")
        return 0

    dl = Downloader(ffhq_dir, args.url_template, args.max_retries, args.max_refusals,
                    args.min_pause, args.max_pause, args.give_up_after)
    done, failed, kinds = 0, [], {}
    t0, last_print = time.time(), 0.0
    with ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(dl.fetch, s): s for s in todo}
        try:
            for fut in as_completed(futures):
                try:
                    fut.result()
                    done += 1
                except DriveError as e:
                    failed.append(futures[fut]["file_path"])
                    kinds[e.kind] = kinds.get(e.kind, 0) + 1
                now = time.time()
                if now - last_print > 10 or done + len(failed) == len(todo):
                    rate = done / max(now - t0, 1e-6)
                    eta = (len(todo) - done - len(failed)) / rate / 60 if rate > 0 else float("inf")
                    print(f"[download] {done:,} ok, {len(failed):,} failed / {len(todo):,} "
                          f"({rate:.1f} files/s, ETA {eta:.0f} min)", flush=True)
                    last_print = now
        except KeyboardInterrupt:
            dl.stop.set()
            print("\n[download] interrupted; verified files are kept, rerun to resume", flush=True)
            ex.shutdown(cancel_futures=True)
            return 130

    if not failed:
        print(f"[download] all {len(todo):,} thumbnails downloaded and verified")
        return 0
    print(f"[download] {len(failed):,} files not downloaded: " + ", ".join(f"{k}={v}" for k, v in kinds.items()))
    print(f"           e.g. {failed[:3]}; responses saved under {ffhq_dir / 'drive_errors'}")
    if dl.stop.is_set():
        print(f"[download] stopped: {dl.stop_reason}. Verified files are kept; rerun later to resume.")
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
