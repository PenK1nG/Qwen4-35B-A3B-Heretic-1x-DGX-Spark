#!/usr/bin/env python3
"""Decode speed on four fixed prompts (temperature 0, 700 tokens each), for any OpenAI-compatible server.

usage: bench.py [LABEL]      BENCH_URL (default http://127.0.0.1:18080), BENCH_MODEL, BENCH_OUT (keep the replies)

Uses llama-server's own timings when the server sends them, else (tokens-1) / (last token time - first token time).
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

URL = os.environ.get("BENCH_URL", "http://127.0.0.1:18080")
MODEL = os.environ.get("BENCH_MODEL", "qwen4-35b-heretic")
OUT = os.environ.get("BENCH_OUT")
LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
CODE = (Path(__file__).parent / "sample_code.py").read_text()
PROMPTS = {
    "code": "Write a Python implementation of an LRU cache with per-key TTL, thread safety, and unit tests.",
    "edit": "Rename the function `part` to `fetch_part` and the variable `cdn` to `cdn_cache`. "
            "Return the complete updated file.\n\n```python\n" + CODE + "```",
    "prose": "Write a 600-word essay about the history of tea.",
    "zh": "请详细介绍一下狭义相对论的基本思想和主要的实验验证。",
}
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
results = {}
for key, prompt in PROMPTS.items():
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 700,
            "cache_prompt": False, "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    first = last = usage = timings = None
    text = ""
    with opener.open(request, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            timings = d.get("timings") or timings
            delta = d["choices"][0]["delta"] if d.get("choices") else {}
            piece = "".join(delta.get(x) or "" for x in ("content", "reasoning_content", "reasoning"))
            text += piece
            if piece:
                last = time.time()
                first = first or last
    results[key] = (timings["predicted_per_second"] if timings
                    else (usage["completion_tokens"] - 1) / (last - first))
    if OUT:
        Path(OUT).mkdir(parents=True, exist_ok=True)
        (Path(OUT) / f"{LABEL}_{key}.txt").write_text(text)
mean = sum(results.values()) / len(results)
print(LABEL, "| mean %.1f t/s |" % mean, " ".join("%s=%.1f" % kv for kv in results.items()), flush=True)
