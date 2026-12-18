"""在真实 vLLM 上量三件事，决定裁判怎么接真实引擎。只用标准库，在 GPU 机器上直接跑。

1. 起服务要多久（docker run 到 /health 返回 200）。
2. 测量噪声：同一次启动里连续测几组，和重启之后再测，分开统计。
3. 同一份代码的输出差多少：贪心解码回放，同一次启动里先后两次、逐个发和同时发、不同启动之间，
   比较词元序列在哪里分叉，分叉之前 logprob 差多少。

用法：python3 vllm_probe.py --out probe.jsonl [--starts 3] [--groups 5]
每个事件写一行 JSON，分析在本地做。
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

NAME = "rsi-probe"
PORT = 8100
IMAGE = "vllm/vllm-openai:qwen4"
MODEL = "/models/Qwen4-35B-A3B-FP8"
ARGS = ["--served-model-name", "qwen4", "--host", "127.0.0.1", "--port", str(PORT),
        "--trust-remote-code", "--enable-prefix-caching", "--tensor-parallel-size", "1",
        "--max-model-len", "32768", "--gpu-memory-utilization", "0.80",
        "--disable-flashinfer-autotune", "--attention-config.indexer_kv_dtype", "fp8"]

# 负载：名字、提示词大约多少个英文单词、输出词元数、并发、每组请求数
WORKLOADS = [("W0", 700, 128, 1, 6), ("W1", 3000, 16, 1, 6), ("W2", 150, 256, 4, 8)]
WORDS = ("the of and to in is that for it as was with on be by this are from at or an but not which have "
         "system model data value time result process request server memory token batch layer cache").split()

REPLAY = [
    "请用三句话解释什么是 KV 缓存。",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "银行核心系统迁移到分布式架构时，最需要注意的三个风险是什么？",
    "Explain the difference between TTFT and TPOT for an LLM inference server.",
    "把下面这句话翻译成英文：推理服务的吞吐量取决于批大小和显存带宽。",
    "List five prime numbers greater than 100 and explain how you checked them.",
]


def log(out, **rec):
    rec["t"] = round(time.time(), 3)
    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out.flush()
    print(json.dumps(rec, ensure_ascii=False)[:300], flush=True)


def sh(*cmd, check=True):
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def healthy() -> bool:
    try:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
        c.request("GET", "/health")
        ok = c.getresponse().status == 200
        c.close()
        return ok
    except OSError:
        return False


def start(timeout_s=1200) -> float:
    sh("docker", "rm", "-f", NAME, check=False)
    t0 = time.time()
    sh("docker", "run", "-d", "--name", NAME, "--gpus", "all", "--ipc=host", "--network", "host",
       "-v", "/home/admin/models:/models", "-e", "VLLM_USE_RUST_FRONTEND=1", IMAGE, MODEL, *ARGS)
    while time.time() - t0 < timeout_s:
        if healthy():
            return time.time() - t0
        if sh("docker", "inspect", "-f", "{{.State.Running}}", NAME, check=False).stdout.strip() != "true":
            raise RuntimeError("容器退出了：\n" + sh("docker", "logs", "--tail", "40", NAME, check=False).stderr[-3000:])
        time.sleep(2)
    raise RuntimeError("服务就绪超时")


def stop(log_path: str) -> float:
    with open(log_path, "w", encoding="utf-8") as f:
        subprocess.run(["docker", "logs", NAME], stdout=f, stderr=subprocess.STDOUT, check=False)
    t0 = time.time()
    sh("docker", "stop", "-t", "30", NAME, check=False)
    sh("docker", "rm", "-f", NAME, check=False)
    return time.time() - t0


def post_stream(body: dict) -> dict:
    """发一个流式补全请求，记录首个词元、最后一个词元和结束的时间。"""
    body = {"model": "qwen4", "stream": True, "stream_options": {"include_usage": True}, **body}
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    t0 = time.perf_counter()
    c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:500]!r}")
    t_first = t_last = None
    usage, toks, lps, tops, chunks = None, [], [], [], 0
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
            lp = ch.get("logprobs")
            if ch.get("text") or (lp and lp.get("tokens")):
                t_last = time.perf_counter()
                t_first = t_first or t_last
                chunks += 1
            if lp and lp.get("tokens"):
                toks += lp["tokens"]
                lps += lp["token_logprobs"]
                tops += lp.get("top_logprobs") or []
    t_end = time.perf_counter()
    c.close()
    n = usage["completion_tokens"] if usage else len(toks)
    return {"ttft": t_first - t0 if t_first else None, "e2e": t_end - t0, "n_out": n, "chunks": chunks,
            "n_in": usage["prompt_tokens"] if usage else None,
            "tpot": (t_last - t_first) / (n - 1) if t_first and n > 1 else None,
            "tokens": toks, "lps": lps, "tops": tops}


def prompt(words: int, rng: random.Random) -> str:
    # 开头一段随机编号，保证每个请求的前缀都不同，前缀缓存命中不了
    return f"[{rng.getrandbits(64):016x}] " + " ".join(rng.choices(WORDS, k=words))


def group(out, start_i, g, rng):
    for name, words, max_tokens, conc, n in WORKLOADS:
        ps = [prompt(words, rng) for _ in range(n)]
        body = lambda p: {"prompt": p, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True}
        t0 = time.perf_counter()
        with ThreadPoolExecutor(conc) as ex:
            recs = list(ex.map(lambda p: post_stream(body(p)), ps))
        wall = time.perf_counter() - t0
        for r in recs:
            r.pop("tokens"), r.pop("lps"), r.pop("tops")
        log(out, ev="group", start=start_i, g=g, wl=name, wall=wall, reqs=recs)


def replay(out, start_i, tag, concurrent):
    body = lambda p: {"prompt": p, "max_tokens": 64, "temperature": 0, "logprobs": 5,
                      "return_tokens_as_token_ids": True}
    if concurrent:
        with ThreadPoolExecutor(len(REPLAY)) as ex:
            recs = list(ex.map(lambda p: post_stream(body(p)), REPLAY))
    else:
        recs = [post_stream(body(p)) for p in REPLAY]
    log(out, ev="replay", start=start_i, tag=tag, concurrent=concurrent,
        outs=[{"tokens": r["tokens"], "lps": r["lps"], "tops": r["tops"]} for r in recs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--groups", type=int, default=5)
    a = ap.parse_args()
    rng = random.Random(20261216)
    with open(a.out, "a", encoding="utf-8") as out:
        log(out, ev="begin", image=IMAGE, model=MODEL, args=ARGS, workloads=WORKLOADS)
        for s in range(a.starts):
            ready = start()
            log(out, ev="ready", start=s, ready_s=ready)
            first = post_stream({"prompt": prompt(50, rng), "max_tokens": 16, "temperature": 0, "ignore_eos": True})
            log(out, ev="sanity", start=s, n_out=first["n_out"], chunks=first["chunks"], ttft=first["ttft"])
            if first["n_out"] != 16:
                sys.exit("ignore_eos 没生效，输出词元数不对")
            for name, words, max_tokens, conc, n in WORKLOADS:      # 预热，不记录
                for _ in range(2):
                    post_stream({"prompt": prompt(words, rng), "max_tokens": max_tokens, "temperature": 0,
                                 "ignore_eos": True})
            replay(out, s, "a", concurrent=False)
            for g in range(a.groups):
                group(out, s, g, rng)
            replay(out, s, "b", concurrent=False)
            replay(out, s, "c", concurrent=True)
            log(out, ev="stopped", start=s, stop_s=stop(f"{a.out}.start{s}.log"))
        log(out, ev="end")


if __name__ == "__main__":
    main()
