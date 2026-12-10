#!/usr/bin/env python3
"""Checks of a running server: wall-clock speed (greedy and sampled), cold prefill, an exact-edit test, a tool call.

usage: verify.py             BENCH_URL, BENCH_MODEL as in bench.py; run it on the Spark
"""
import difflib
import json
import os
import re
import time
import urllib.request
import uuid
from pathlib import Path

URL = os.environ.get("BENCH_URL", "http://127.0.0.1:18080")
MODEL = os.environ.get("BENCH_MODEL", "qwen4-35b-heretic")
HERE = Path(__file__).resolve().parent
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(body):
    return urllib.request.Request(URL + "/v1/chat/completions", json.dumps({"model": MODEL, **body}).encode(),
                                  {"Content-Type": "application/json"})


def ask(prompt, max_tokens, temperature=0.0):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time()
    first = last = usage = None
    content = thinking = ""
    with opener.open(post(body), timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            if not d.get("choices"):
                continue
            delta = d["choices"][0]["delta"]
            a = delta.get("content") or ""
            b = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if a or b:
                last = time.time()
                first = first or last
            content += a
            thinking += b
    return {"ttft": (first or time.time()) - t0, "total": time.time() - t0, "first": first, "last": last,
            "usage": usage, "content": content, "thinking": thinking}


def speed(r):
    n = r["usage"]["completion_tokens"]
    return "stream %.1f t/s | whole request %.1f t/s (n=%d, ttft %.2fs)" % (
        (n - 1) / max(r["last"] - r["first"], 1e-6), n / r["total"], n, r["ttft"])


print("== decode")
for temperature in (0.0, 0.7):
    for name, prompt in (("code", "Write a Python implementation of an LRU cache with per-key TTL, thread safety, and unit tests."),
                         ("zh", "请详细介绍一下狭义相对论的基本思想和主要的实验验证。")):
        print(f"temp={temperature} {name}:", speed(ask(prompt, 1500, temperature)))

print("== cold prefill (a fresh first line each time, so nothing is cached)")
sources = HERE.parent
work = Path(os.environ.get("WORK", Path.home() / "qwen4-spark"))
if (work / "hibana").is_dir():
    sources = work / "hibana" / "hibana"
corpus = "\n".join(p.read_text() for p in sorted(sources.rglob("*.py")))
for chars in (8000, 30000, 30000, 120000, 120000, 400000):
    if chars > len(corpus):
        continue
    r = ask(f"# {uuid.uuid4().hex}\n" + corpus[:chars] + "\n\nIn one sentence, what does this code do?", 120)
    n = r["usage"]["prompt_tokens"]
    print(f"prompt {n:6d} tokens: ttft {r['ttft']:.2f}s = {n / r['ttft']:.0f} t/s", flush=True)

print("== exact edit")
code = (HERE / "sample_code.py").read_text()
r = ask("Rename the function `part` to `fetch_part` and the variable `cdn` to `cdn_cache`. "
        "Return the complete updated file.\n\n```python\n" + code + "```", 6000)
blocks = re.findall(r"```(?:python)?\n(.*?)```", r["content"] or r["thinking"], re.S)
reply = blocks[-1] if blocks else ""
want = [re.sub(r"\bcdn\b", "cdn_cache", re.sub(r"\bpart\b(?=\()", "fetch_part", line)) for line in code.splitlines()]
wrong = [line for line in difflib.unified_diff(want, reply.splitlines(), lineterm="", n=0)
         if line[:1] in "+-" and line[:3] not in ("+++", "---")]
print(speed(r), f"| lines that differ from a plain rename: {len(wrong)}")

print("== tool call")
tool = {"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
with opener.open(post({"messages": [{"role": "user", "content": "What is the weather in Paris right now?"}],
                       "tools": [tool], "temperature": 0, "max_tokens": 600}), timeout=600) as r:
    choice = json.load(r)["choices"][0]
print(choice["finish_reason"], json.dumps(choice["message"].get("tool_calls"))[:200])
