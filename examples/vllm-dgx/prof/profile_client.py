"""在已经起好的 vLLM 服务上按任务书负载跑一遍，并用 /start_profile /stop_profile 抓 torch trace。

只依赖标准库，在 DGX 上直接跑：
    python3 profile_client.py --port 8100 --out profile.jsonl
"""
from __future__ import annotations

import argparse
import http.client
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

WORDS = ("the of and to in is that for it as was with on be by this are from at or an but not which have "
         "system model data value time result process request server memory token batch layer cache").split()

# task.toml 里的三个负载（W3 留出只用于交付，不在这里测）
WORKLOADS = {
    "W0": {"prompt_len": 700, "max_tokens": 128, "requests": 6, "concurrency": 1},
    "W1": {"prompt_len": 3000, "max_tokens": 16, "requests": 6, "concurrency": 1},
    "W2": {"prompt_len": 150, "max_tokens": 256, "requests": 8, "concurrency": 4},
}
DROP_CACHE = ("/home/admin/rsi-dgx/rsi-infra-mini/examples/vllm-dgx/drop-weights-cache.py",
              "/home/admin/models/Qwen4-35B-A3B-FP8")


def log(out, **rec):
    rec["t"] = round(time.time(), 3)
    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out.flush()
    print(json.dumps(rec, ensure_ascii=False)[:400], flush=True)


def healthy(port: int) -> bool:
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        c.request("GET", "/health")
        ok = c.getresponse().status == 200
        c.close()
        return ok
    except OSError:
        return False


def wait_ready(port: int, timeout_s: int = 1200) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if healthy(port):
            return time.time() - t0
        time.sleep(2)
    raise RuntimeError("服务就绪超时")


def post(port: int, path: str, body: dict | None = None, timeout: int = 60):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    data = json.dumps(body or {})
    c.request("POST", path, data, {"Content-Type": "application/json"})
    r = c.getresponse()
    payload = r.read()
    c.close()
    return r.status, payload[:1000]


def post_stream(port: int, body: dict) -> dict:
    body = {"model": "qwen4", "stream": True, "stream_options": {"include_usage": True}, **body}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    t0 = time.perf_counter()
    c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:500]!r}")
    t_first = t_last = None
    usage = None
    chunks = 0
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices") or []:
            if ch.get("text"):
                t_last = time.perf_counter()
                t_first = t_first or t_last
                chunks += 1
    t_end = time.perf_counter()
    c.close()
    n = usage["completion_tokens"] if usage else None
    return {"ttft": t_first - t0 if t_first else None, "e2e": t_end - t0,
            "tpot": (t_last - t_first) / (n - 1) if t_first and n and n > 1 else None,
            "n_out": n, "n_in": usage["prompt_tokens"] if usage else None, "chunks": chunks}


def prompt(words: int, rng: random.Random) -> str:
    return f"[{rng.getrandbits(64):016x}] " + " ".join(rng.choices(WORDS, k=words))


def run_group(port: int, wl: dict, rng: random.Random):
    ps = [prompt(wl["prompt_len"], rng) for _ in range(wl["requests"])]
    body = lambda p: {"prompt": p, "max_tokens": wl["max_tokens"], "temperature": 0, "ignore_eos": True}
    t0 = time.perf_counter()
    with ThreadPoolExecutor(wl["concurrency"]) as ex:
        recs = list(ex.map(lambda p: post_stream(port, body(p)), ps))
    return time.perf_counter() - t0, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--skip-drop-cache", action="store_true")
    a = ap.parse_args()
    rng = random.Random(20261218)
    with open(a.out, "a", encoding="utf-8") as out:
        ready_s = wait_ready(a.port)
        log(out, ev="ready", ready_s=ready_s)
        if not a.skip_drop_cache:
            t0 = time.time()
            r = subprocess.run([sys.executable, *DROP_CACHE], capture_output=True, text=True)
            log(out, ev="drop_cache", rc=r.returncode, s=round(time.time() - t0, 2),
                stdout=r.stdout.strip()[:200], stderr=r.stderr.strip()[:200])
        # 预热
        for name, wl in WORKLOADS.items():
            for _ in range(a.warmup):
                post_stream(a.port, {"prompt": prompt(wl["prompt_len"], rng),
                                     "max_tokens": wl["max_tokens"], "temperature": 0, "ignore_eos": True})
            log(out, ev="warmup", wl=name, n=a.warmup)
        for name, wl in WORKLOADS.items():
            st, body = post(a.port, "/start_profile", {"profile_prefix": name})
            log(out, ev="start_profile", wl=name, status=st, body=body.decode("utf-8", "replace"))
            if st != 200:
                raise SystemExit(f"/start_profile failed: {st} {body!r}")
            time.sleep(1.0)
            wall, recs = run_group(a.port, wl, rng)
            st2, body2 = post(a.port, "/stop_profile")
            log(out, ev="stop_profile", wl=name, status=st2, body=body2.decode("utf-8", "replace"))
            log(out, ev="group", wl=name, wall=wall,
                reqs=[{k: r[k] for k in ("ttft", "e2e", "tpot", "n_out", "n_in")} for r in recs])
            time.sleep(3.0)
        log(out, ev="end")


if __name__ == "__main__":
    main()