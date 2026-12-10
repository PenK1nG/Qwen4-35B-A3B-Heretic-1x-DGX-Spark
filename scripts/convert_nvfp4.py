#!/usr/bin/env python3
"""Put the Heretic v2 edit into RadixArk's NVFP4 checkpoint of Qwen4-35B-A3B.

usage: convert_nvfp4.py [--base DIR] [--delta DIR] [--out DIR] [--jobs N] [--validate]

The 35 dense tensors are stored as BF16 in the NVFP4 checkpoint and are copied as they are. The 1,792 changed
experts are re-quantized to NVFP4 (block scales picked for the least squared error). Everything else is taken from
the base byte for byte; shards without a change are hard links.

--validate converts nothing: it re-quantizes three experts Heretic did not touch from the BF16 weights and compares
them with the official NVFP4 bytes.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPEC = json.load(open(REPO / "data" / "heretic-delta.json"))
PRE = "model.language_model.layers."
HDR = {}


def header(path):
    if path not in HDR:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        HDR[path] = {k: (v["dtype"], 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
                     for k, v in h.items() if k != "__metadata__"}
    return HDR[path]


def read(path, name):
    dtype, off, size = header(path)[name]
    with open(path, "rb") as f:
        f.seek(off)
        return dtype, f.read(size)


def bf16(buf):
    return (np.frombuffer(buf, "<u2").astype(np.uint32) << 16).view(np.float32)


# NVFP4: 4-bit sign-magnitude codes, an E4M3 scale per 16 weights, one FP32 scale per tensor
E4M3 = np.array([(m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
                 for e, m in ((c >> 3, c & 7) for c in range(127))], np.float32)
MAG = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
MID = (MAG[:-1] + MAG[1:]) / 2
SEARCH = [0, -1, 1, -2, 2, -3, 3, 4, 5, 6, 7, 8]


def to_e4m3(x):
    x = np.minimum(x, 448.0)
    hi = np.clip(np.searchsorted(E4M3, x), 1, len(E4M3) - 1)
    lo = hi - 1
    dl, dh = x - E4M3[lo], E4M3[hi] - x
    return np.where((dl < dh) | ((dl == dh) & (lo % 2 == 0)), lo, hi).astype(np.uint8)


def fp4(q):
    a = np.abs(q)
    mag = np.searchsorted(MID, a, side="left")
    mag += (np.isin(a, MID) & (mag % 2 == 1))  # exact ties go to the even code
    return (mag | (np.signbit(q) << 3)).astype(np.uint8)


def quantize(w):
    """[rows, cols] float32 -> (packed fp4, e4m3 block scales, tensor scale)."""
    rows, cols = w.shape
    g = np.float32(np.abs(w).max() / np.float32(448 * 6))
    b = w.reshape(rows, cols // 16, 16)
    base = to_e4m3(np.abs(b).max(-1) / np.float32(6) / g).astype(np.int16)
    best_err = np.full(base.shape, np.inf, np.float32)
    best_s = base.copy()
    best_c = np.zeros(b.shape, np.uint8)
    for k in SEARCH:
        s = np.clip(base + k, 0, 126)
        sv = (E4M3[s] * g)[..., None]
        q = np.divide(b, sv, out=np.zeros_like(b), where=sv > 0)
        c = fp4(q)
        err = ((MAG[c & 7] * sv - np.abs(b)) ** 2).sum(-1)
        better = err < best_err
        best_err[better], best_s[better], best_c[better] = err[better], s[better], c[better]
    code = best_c.reshape(rows, cols)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8), best_s.astype(np.uint8), g


def dequantize(packed, s, g):
    code = np.empty((packed.shape[0], packed.shape[1] * 2), np.uint8)
    code[:, 0::2], code[:, 1::2] = packed & 15, packed >> 4
    v = MAG[code & 7] * np.where(code & 8, -1.0, 1.0).astype(np.float32)
    return v * (E4M3[s] * g).repeat(16, axis=1)


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def official_expert(base, wm, layer, e):
    name = f"{PRE}{layer}.mlp.experts.{e}.down_proj."
    path = base / wm[name + "weight"]
    packed = np.frombuffer(read(path, name + "weight")[1], np.uint8).reshape(2048, 256)
    s = np.frombuffer(read(path, name + "weight_scale")[1], np.uint8).reshape(2048, 32)
    g = np.frombuffer(read(path, name + "weight_scale_2")[1], np.float32)[0]
    return path.name, name, packed, s, g


def requant(job):
    base, delta, wm, layer, position, e = job
    n = SPEC["expert_bytes"]
    with open(delta / "experts" / f"L{layer}.bin", "rb") as f:
        f.seek(position * n)
        w = bf16(f.read(n)).reshape(2048, 512)
    shard, name, packed, s, g = official_expert(base, wm, layer, e)
    mine, ms, mg = quantize(w)
    return shard, name, mine.tobytes(), ms.tobytes(), np.float32(mg).tobytes(), cos(dequantize(packed, s, g), w)


def validate(base, wm):
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    x, n = SPEC["experts"][0], SPEC["expert_bytes"]
    url = f"{endpoint}/{SPEC['repo']}/resolve/{SPEC['revision']}/{x['file']}"
    for e in [e for e in range(256) if e not in x["changed"]][:3]:
        a = x["start"] + e * n
        request = urllib.request.Request(url, headers={"Range": f"bytes={a}-{a + n - 1}", "User-Agent": "model-downloader"})
        with urllib.request.urlopen(request, timeout=600) as r:
            w = bf16(r.read()).reshape(2048, 512)
        _, _, packed, s, g = official_expert(base, wm, x["layer"], e)
        mine, ms, mg = quantize(w)
        same = (((mine & 15) == (packed & 15)).mean() + ((mine >> 4) == (packed >> 4)).mean()) / 2
        print(f"layer {x['layer']} expert {e}: tensor scale {mg:.8g} vs official {g:.8g} | "
              f"block scales equal {np.mean(ms == s):.1%} | weights equal {same:.1%} | "
              f"cos to BF16: official {cos(dequantize(packed, s, g), w):.5f}, this script {cos(dequantize(mine, ms, mg), w):.5f}")


def convert(base, delta, out, wm, jobs):
    touched = {wm[t["name"]] for t in SPEC["dense"]}
    touched |= {wm[f"{PRE}{x['layer']}.mlp.experts.{e}.down_proj.weight"] for x in SPEC["experts"] for e in x["changed"]}
    for dirpath, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        d = out / os.path.relpath(dirpath, base)
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            src, dst = Path(dirpath) / f, d / f
            if dst.exists():
                dst.unlink()
            if f in touched:
                shutil.copyfile(src, dst)
            else:
                os.link(src.resolve(), dst)
    handles = {f: open(out / f, "r+b") for f in touched}

    def write(shard, name, data):
        _, off, size = header(base / shard)[name]
        assert len(data) == size, (name, len(data), size)
        handles[shard].seek(off)
        handles[shard].write(data)

    for t in SPEC["dense"]:
        shard = wm[t["name"]]
        dtype, old = read(base / shard, t["name"])
        new = (delta / "dense" / f"{t['name']}.bin").read_bytes()
        assert dtype == "BF16" and len(new) == len(old), (t["name"], dtype, len(old), len(new))
        similarity = cos(bf16(old), bf16(new))
        assert similarity > 0.9, (t["name"], similarity)
        write(shard, t["name"], new)
        print(f"dense {t['name'].split('layers.')[1]} cos to original={similarity:.4f}")
    with Pool(jobs) as pool:
        for x in SPEC["experts"]:
            work = [(base, delta, wm, x["layer"], i, e) for i, e in enumerate(x["changed"])]
            sims = []
            for shard, name, mine, ms, mg, similarity in pool.imap_unordered(requant, work, 4):
                sims.append(similarity)
                write(shard, name + "weight", mine)
                write(shard, name + "weight_scale", ms)
                write(shard, name + "weight_scale_2", mg)
            assert min(sims) > 0.8, (x["layer"], min(sims))
            print(f"layer {x['layer']}: {len(sims)} experts re-quantized, cos to original min={min(sims):.4f} "
                  f"mean={np.mean(sims):.4f}", flush=True)
    for h in handles.values():
        h.close()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check(base, out):
    expected = REPO / "data" / "checkpoint.sha256"
    wrong, total = [], 0
    for line in expected.read_text().splitlines():
        digest, name = line.split()
        total += 1
        if sha256(out / name) != digest:
            wrong.append(name)
    if wrong and all(w.startswith(("model-00010-", "model-00011-")) for w in wrong):
        # these two hold the MTP layer, which differs between the ModelScope and Hugging Face copies of the base
        spec = json.load(open(REPO / "data" / "modelscope.json"))["base"]["files"]
        modelscope = {f["path"]: f["sha256"] for f in spec}
        if all(sha256(base / w) != modelscope[w] for w in wrong):
            print(f"{total - len(wrong)}/{total} shards match. {wrong} differ because the base is not the ModelScope "
                  "copy: its MTP layer (unused here) is different. This path has not been run end to end.")
            return
    if wrong:
        raise SystemExit(f"CHECKSUM MISMATCH in {len(wrong)}/{total} shards: {wrong}")
    print(f"CHECKSUMS MATCH ({total}/{total} shards are byte-identical to the measured checkpoint)")


def main():
    work = Path(os.environ.get("WORK", Path.home() / "qwen4-spark"))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", type=Path, default=work / "base-nvfp4")
    ap.add_argument("--delta", type=Path, default=work / "delta")
    ap.add_argument("--out", type=Path, default=work / "nvfp4-heretic")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    wm = json.load(open(a.base / "model.safetensors.index.json"))["weight_map"]
    if a.validate:
        return validate(a.base, wm)
    convert(a.base, a.delta, a.out, wm, a.jobs)
    check(a.base, a.out)
    print("CONVERT_OK ->", a.out)


if __name__ == "__main__":
    main()
