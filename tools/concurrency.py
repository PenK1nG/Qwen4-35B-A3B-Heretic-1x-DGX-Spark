"""Aggregate and per-request decode speed with N requests at once.  usage: concurrency.py N [N ...]"""
import json, os, statistics, sys, threading, time, urllib.request
URL = os.environ.get("BENCH_URL", "http://127.0.0.1:18080")
TEMP = float(os.environ.get("TEMP", "0"))
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
topics = ["tea", "the printing press", "bridges", "coral reefs", "the Silk Road", "volcanoes", "jazz", "vaccines",
          "glaciers", "chess", "the compass", "honeybees", "aqueducts", "satellites", "origami", "tides"]
kinds = ["Write a 400-word essay about {}.", "Write a Python class that models {} with unit tests.",
         "请详细介绍一下{}的历史和原理。", "List twenty detailed facts about {}, one paragraph each."]
prompts = [k.format(t) for k in kinds for t in topics]

def one(i, out, start):
    body = {"model": "qwen4-35b-heretic", "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
            "temperature": TEMP, "max_tokens": 400, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start.wait()
    first = last = usage = None
    with op.open(req, timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            if d.get("choices") and any(d["choices"][0]["delta"].get(x) for x in ("content", "reasoning_content", "reasoning")):
                last = time.time(); first = first or last
    out[i] = (first, last, usage["completion_tokens"])

for n in map(int, sys.argv[1:]):
    out, start = {}, threading.Event()
    threads = [threading.Thread(target=one, args=(i, out, start)) for i in range(n)]
    for t in threads:
        t.start()
    time.sleep(1)
    t0 = time.time(); start.set()
    for t in threads:
        t.join()
    if len(out) != n:
        print(f"{n:3d} requests: {n - len(out)} FAILED"); continue
    total = sum(v[2] for v in out.values())
    wall = max(v[1] for v in out.values()) - t0
    each = statistics.median((v[2] - 1) / max(v[1] - v[0], 1e-6) for v in out.values())
    ttft = statistics.median(v[0] - t0 for v in out.values())
    print(f"{n:3d} requests: aggregate {total / wall:7.1f} t/s | each (median) {each:6.1f} t/s | first token {ttft:5.2f}s | {total} tokens in {wall:.1f}s", flush=True)
