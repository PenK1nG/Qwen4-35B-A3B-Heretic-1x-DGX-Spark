#!/usr/bin/env python3
"""Download only what Heretic v2 changed, using HTTP range requests on its BF16 repository.

usage: fetch_heretic.py OUTDIR

data/heretic-delta.json lists 35 dense tensors and, for 14 expert tensors, which 128 of the 256 experts differ,
with the SHA-256 of each result. Writes OUTDIR/dense/<tensor>.bin and OUTDIR/experts/L<layer>.bin (the changed
experts back to back, in index order). Safe to interrupt and run again.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SPEC = json.load(open(Path(__file__).resolve().parents[1] / "data" / "heretic-delta.json"))
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
OUT = Path(sys.argv[1])
EXPERT = SPEC["expert_bytes"]
RUN = 8  # most experts one request asks for
resolved = {}  # file -> the CDN address the hub redirected to, so that it is asked once per file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(file, start, size, path):
    """One byte range into `path`, resuming a partial download."""
    if path.exists() and path.stat().st_size == size:
        return
    part = path.with_name(path.name + ".part")
    url = f"{ENDPOINT}/{SPEC['repo']}/resolve/{SPEC['revision']}/{file}"
    error = None
    for attempt in range(60):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            part.replace(path)
            return
        request = urllib.request.Request(resolved.get(file, url), headers={
            "Range": f"bytes={start + have}-{start + size - 1}", "User-Agent": "model-downloader"})
        try:
            with urllib.request.urlopen(request, timeout=60) as r, open(part, "ab") as f:
                if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start + have}-"):
                    raise OSError(f"unexpected response {r.status}")
                resolved[file] = r.geturl()
                while have < size:
                    block = r.read(min(1 << 18, size - have))
                    if not block:
                        break
                    f.write(block)
                    have += len(block)
        except OSError as e:
            error = e
            resolved.pop(file, None)  # the CDN address may have expired
            time.sleep(min(2 * attempt + 1, 30))
    raise SystemExit(f"gave up on {path.name}: {error}")


def dense(t):
    path = OUT / "dense" / f"{t['name']}.bin"
    fetch(t["file"], t["start"], t["size"], path)
    if sha256(path) != t["sha256"]:
        path.unlink()
        raise SystemExit(f"checksum mismatch: {t['name']} (removed; run again)")
    print("ok", t["name"], flush=True)


def expert_layer(x, pool):
    path = OUT / "experts" / f"L{x['layer']}.bin"
    if not (path.exists() and path.stat().st_size == len(x["changed"]) * EXPERT):
        runs = []  # [first expert, count] of consecutive changed experts
        for e in x["changed"]:
            if runs and e == runs[-1][0] + runs[-1][1] and runs[-1][1] < RUN:
                runs[-1][1] += 1
            else:
                runs.append([e, 1])
        parts = [OUT / "experts" / f"L{x['layer']}.e{first:03d}" for first, _ in runs]
        list(pool.map(lambda r: fetch(x["file"], x["start"] + r[0][0] * EXPERT, r[0][1] * EXPERT, r[1]),
                      zip(runs, parts)))
        with open(path, "wb") as f:
            for p in parts:
                f.write(p.read_bytes())
        for p in parts:
            p.unlink()
    if sha256(path) != x["sha256"]:
        path.unlink()
        raise SystemExit(f"checksum mismatch: experts of layer {x['layer']} (removed; run again)")
    print(f"ok layer {x['layer']}: {len(x['changed'])} experts", flush=True)


def main():
    (OUT / "dense").mkdir(parents=True, exist_ok=True)
    (OUT / "experts").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(dense, SPEC["dense"]))
        for x in SPEC["experts"]:
            expert_layer(x, pool)
    print("DELTA_OK")


if __name__ == "__main__":
    main()
