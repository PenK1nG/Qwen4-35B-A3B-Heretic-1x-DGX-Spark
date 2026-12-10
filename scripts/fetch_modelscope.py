#!/usr/bin/env python3
"""Download the base checkpoint or the draft model from ModelScope, pinned by commit and SHA-256.

usage: fetch_modelscope.py base|draft OUTDIR

The file list is data/modelscope.json. Safe to interrupt and run again: finished files are checked and skipped,
partial ones resumed.
"""
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SPEC = json.load(open(Path(__file__).resolve().parents[1] / "data" / "modelscope.json"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(base_url, out, item):
    path, size = out / item["path"], item["size"]
    if path.exists() and path.stat().st_size == size and sha256(path) == item["sha256"]:
        print("ok", item["path"], flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    url = base_url + urllib.parse.quote(item["path"])
    error = None
    for attempt in range(100):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        headers = {"User-Agent": "model-downloader"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if have and r.status != 206:
                    have = 0  # the server sent the whole file: start over
                with open(part, "ab" if have else "wb") as f:
                    while block := r.read(1 << 18):
                        f.write(block)
        except OSError as e:
            error = e
            time.sleep(min(2 * attempt + 1, 30))
    if not part.exists() or part.stat().st_size != size:
        raise SystemExit(f"gave up on {item['path']}: {error}")
    if sha256(part) != item["sha256"]:
        part.unlink()
        raise SystemExit(f"checksum mismatch: {item['path']} (removed; run again)")
    part.replace(path)
    print("downloaded", item["path"], flush=True)


def main():
    what, out = SPEC[sys.argv[1]], Path(sys.argv[2])
    base_url = f"https://modelscope.cn/models/{what['repo']}/resolve/{what['revision']}/"
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda item: fetch(base_url, out, item), what["files"]))
    print("MODELSCOPE_OK", sys.argv[1])


if __name__ == "__main__":
    main()
