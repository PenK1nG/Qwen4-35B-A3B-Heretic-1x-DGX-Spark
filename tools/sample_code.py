"""Parallel, resumable range downloader.  usage: parfetch.py ROOT SPEC OUTDIR [LOGFILE:MARKER]"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.expanduser(sys.argv[1])
spec = json.load(open(os.path.join(ROOT, sys.argv[2])))
OUT = os.path.join(ROOT, sys.argv[3])
RELAY = "http://192.0.2.1:8000/"
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
CHUNK = 8 << 20
cdn = {}

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def size_of(p):
    return os.path.getsize(p) if os.path.exists(p) else -1

def part(fd, url, src, dst, n):
    got, wait = 0, 5
    for _ in range(200):
        req = urllib.request.Request(cdn.get(url, url), headers={
            "Range": f"bytes={src + got}-{src + n - 1}", "User-Agent": "model-downloader"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {src + got}-"):
                    raise OSError(f"bad range response {r.status}")
                cdn[url] = r.geturl()
                while got < n:
                    b = r.read(min(1 << 18, n - got))
                    if not b:
                        break
                    os.pwrite(fd, b, dst + got)
                    got += len(b)
            if got == n:
                return
        except Exception as e:
            if cdn.pop(url, None) is None:
                log("retry", e)
                time.sleep(wait)
                wait = min(wait * 2, 120)
    raise SystemExit("giving up")

def run_job(j):
    path = os.path.join(OUT, j["out"])
    if size_of(path) == j["size"]:
        return
    tmp, mark = path + ".par", path + ".done"
    chunks = [(s + o, d + o, min(CHUNK, n - o)) for s, d, n in j["parts"] for o in range(0, n, CHUNK)]
    done = set(map(int, open(mark).read().split())) if os.path.exists(mark) and os.path.exists(tmp) else set()
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, j["size"])
    t, total = time.time(), 0
    with open(mark, "a") as m, ThreadPoolExecutor(8) as ex:
        def one(i):
            s, d, n = chunks[i]
            part(fd, j["url"], s, d, n)
            m.write(f"{i}\n")
            m.flush()
            return n
        total = sum(ex.map(one, [i for i in range(len(chunks)) if i not in done]))
    os.close(fd)
    os.replace(tmp, path)
    os.remove(mark)
    log("fetched", j["out"], j["size"], f"{total / 1e6 / (time.time() - t):.2f} MB/s")

if len(sys.argv) > 4:
    f, marker = sys.argv[4].split(":")
    while not (os.path.exists(os.path.join(ROOT, f)) and marker in open(os.path.join(ROOT, f)).read()):
        time.sleep(30)
os.makedirs(OUT, exist_ok=True)
for j in spec["jobs"]:
    run_job(j)
log("JOBS_DONE")
for name, size in spec.get("pull", []):
    dst = os.path.join(OUT, name)
    while size_of(dst) != size:
        try:
            with LOCAL.open(RELAY + os.path.basename(OUT) + "/" + name, timeout=60) as r, open(dst + ".tmp", "wb") as f:
                while b := r.read(1 << 22):
                    f.write(b)
            if size_of(dst + ".tmp") == size:
                os.replace(dst + ".tmp", dst)
                log("pulled", name)
        except Exception:
            time.sleep(30)
log("ALL_DONE")
